"""camera.py - third-person (over-the-shoulder) and first-person camera.

Same yaw/pitch idea as the course's Camera class (lab 08), but instead of
flying freely, the camera ORBITS a point just above the player's shoulder:

    front    = direction we look (from yaw + pitch)
    position = pivot - front * distance

so moving the mouse swings the camera around the character.  The view
matrix is built with glm.lookAt(position, target, up).
"""
import math

import glm
import numpy as np


class ThirdPersonCamera:
    def __init__(self):
        self.yaw = 0.0                  # radians; 0 = looking along +z
        self.pitch = -0.12
        self.distance = 4.2             # wanted distance behind the player
        self.current = 4.2              # actual distance (shorter when a tree is in the way)
        self.first_person = False
        self.sensitivity = 0.0025
        self.fov = 60.0
        self.position = glm.vec3(0, 2, -4)
        self.front = glm.vec3(0, 0, 1)
        self.shake = 0.0                # > 0 = shaking (creature very close)
        self.time = 0.0

    def mouse(self, dx, dy):
        self.yaw -= dx * self.sensitivity          # mouse right -> turn right
        self.pitch -= dy * self.sensitivity
        self.pitch = max(-1.0, min(0.9, self.pitch))

    def zoom(self, amount):
        self.distance = max(2.2, min(8.0, self.distance - amount * 0.4))

    def compute_front(self):
        cp = math.cos(self.pitch)
        return glm.vec3(cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw))

    def update(self, dt, player, world):
        self.time += dt
        self.front = self.compute_front()
        flat_right = glm.vec3(-math.cos(self.yaw), 0, math.sin(self.yaw))
        if self.first_person:
            self.position = player.head_position() + glm.vec3(0, 0.02, 0) + player.forward() * 0.25
        else:
            pivot = player.pos + glm.vec3(0, 1.7, 0) + flat_right * 0.7      # over the right shoulder
            if world.camera_blocked(np.array([pivot]))[0]:                   # hugging a tree:
                pivot = player.pos + glm.vec3(0, 1.7, 0)                     # use the head instead
            # camera collision: test points on the line pivot -> camera; if one is
            # inside a tree or wall, move the camera in front of it
            ts = np.linspace(0.1, 1.0, 16)
            back = np.array(-self.front)
            pts = np.array(pivot)[None, :] + back[None, :] * (ts * self.distance)[:, None]
            blocked = world.camera_blocked(pts)
            if blocked.any():
                first = int(np.argmax(blocked))
                target = self.distance * (ts[first - 1] if first > 0 else 0.1) * 0.9
            else:
                target = self.distance
            if target < self.current:
                self.current = target                       # snap in at once
            else:
                self.current = min(target, self.current + dt * 4)   # ease back out
            pos = pivot - self.front * self.current
            ground = world.ground(pos.x, pos.z) + 0.35                        # never under the ground
            pos.y = max(pos.y, ground)
            self.position = pos
        if self.shake > 0:
            s = self.shake * 0.06
            self.position += glm.vec3(math.sin(self.time * 53) * s, math.sin(self.time * 61) * s, 0)

    def view_matrix(self):
        up = glm.vec3(0, 1, 0)
        roll = getattr(self, "roll", 0.0)                 # the trailer ride leans the camera in curves
        if roll:
            up = glm.vec3(glm.rotate(glm.mat4(1.0), roll, self.front) * glm.vec4(up, 0.0))
        return glm.lookAt(self.position, self.position + self.front, up)

    def projection(self, aspect):
        return glm.perspective(glm.radians(self.fov), aspect, 0.1, 1000.0)     # far: the mountain ranges

    def aim_point(self, distance=30.0):
        """The spot in the middle of the screen - where the flashlight should point."""
        return self.position + self.front * distance
