"""snow.py - falling snow, drawn entirely on the GPU.

Each flake is ONE POINT (GL_POINTS) with a random "seed" position inside a
box.  The vertex shader moves it: down with time, sideways with the wind and
a little swirl, and WRAPS it (mod) inside a box that follows the camera.
So thousands of flakes fall forever with no work for the CPU at all:
the buffer is uploaded once, and each frame is a single draw call.

The fragment shader draws each point as a soft round dot, lit warmly when
it is close to the lantern, and fades it into the fog.
"""
import math

import ctypes
import numpy as np
from OpenGL import GL

from glutils import Shader


class Snowfall:
    def __init__(self, count=7000, seed=5):
        self.count = count
        self.shader = Shader("snow.vs", "snow.fs")
        rng = np.random.default_rng(seed)
        seeds = rng.random((count, 4)).astype(np.float32)          # xyz in the box, w = personality
        self.vao = GL.glGenVertexArrays(1)
        vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, seeds.nbytes, seeds, GL.GL_STATIC_DRAW)
        GL.glVertexAttribPointer(0, 4, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)

    def draw(self, view, proj, cam_pos, time, viewport_h, fov_deg, env, lantern_pos, lantern_on, amount):
        if amount <= 0:
            return
        sh = self.shader
        sh.use()
        sh.set_mat4("view", view)
        sh.set_mat4("projection", proj)
        sh.set_vec3("cameraPos", cam_pos)
        sh.set_float("time", time)
        sh.set_float("pixelScale", viewport_h / (2.0 * math.tan(math.radians(fov_deg) / 2)))
        sh.set_vec3("fogColor", env["fog_color"])
        sh.set_float("fogDensity", env["fog_density"])
        sh.set_vec3("ambient", env["ambient"])
        sh.set_vec3("lanternPos", lantern_pos)
        sh.set_float("lanternOn", 1.0 if lantern_on else 0.0)
        sh.set_float("amount", amount)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)                 # flakes are hidden behind trees, but don't hide anything
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_POINTS, 0, int(self.count * min(1.0, amount)))
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
