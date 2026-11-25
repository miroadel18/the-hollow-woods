"""characters.py - the player, Adam and the creature.

HIERARCHICAL MODELLING: each body part's matrix is built FROM its parent's
matrix, like a tree:

    root (position + facing)
     └─ hips (bobs up/down while walking)
         ├─ torso ─┬─ head
         │         ├─ left shoulder ── left elbow ── hand
         │         └─ right shoulder ─ right elbow ─ hand ── FLASHLIGHT
         ├─ left hip ── left knee ── foot
         └─ right hip ── right knee ── foot

Rotating a shoulder automatically moves the elbow, hand and flashlight with
it, because their matrices are multiplied onto the shoulder's matrix.
Each part is just a unit cube or sphere, scaled into shape at the end
(the scale is NOT passed on to the children).
"""
import math

import glm
import numpy as np

from cloth import Cloth

IDENTITY = glm.mat4(1.0)
X, Y, Z = glm.vec3(1, 0, 0), glm.vec3(0, 1, 0), glm.vec3(0, 0, 1)


def T(m, x, y, z):
    return glm.translate(m, glm.vec3(x, y, z))


def R(m, angle, axis):
    return glm.rotate(m, angle, axis)


def S(m, x, y, z):
    return glm.scale(m, glm.vec3(x, y, z))


def angle_lerp(a, b, t):
    """Turn from angle a towards angle b the SHORT way round."""
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


class Part:
    """One thing to draw: which mesh, where, and how it looks."""
    __slots__ = ("mesh", "matrix", "texture", "tint", "emission", "alpha", "fog_scale")

    def __init__(self, mesh, matrix, texture, tint=(1, 1, 1), emission=(0, 0, 0), alpha=1.0, fog_scale=1.0):
        self.mesh, self.matrix, self.texture = mesh, matrix, texture
        self.tint, self.emission, self.alpha = tint, emission, alpha
        self.fog_scale = fog_scale


# ======================================================================
# a person (used for the player and for Adam)
# ======================================================================
class Character:
    """A person in a long coat.  Limbs are CAPSULES (pill shapes) hanging down from
    their joint, so rotating the joint swings the whole limb."""

    def __init__(self, pos, coat=(0.17, 0.16, 0.16), scarf=(0.48, 0.07, 0.06), pants=(0.12, 0.12, 0.13),
                 hair=(0.11, 0.07, 0.05), scale=1.0, has_flashlight=True):
        self.pos = glm.vec3(pos)
        self.yaw = 0.0
        self.phase = 0.0
        self.moving = 0.0
        self.running = 0.0
        self.aim_pitch = 0.0
        self.coat, self.scarf, self.pants, self.hair = coat, scarf, pants, hair
        self.scale = scale
        self.has_flashlight = has_flashlight
        self.light_on = True
        self.wave = 0.0
        self.time = 0.0
        self.torch_tip = glm.vec3(pos)

    def forward(self):
        return glm.vec3(math.sin(self.yaw), 0, math.cos(self.yaw))

    def _arm(self, out, shoulder, swing, side, bend, raise_fwd=0.0, sideways=0.0):
        sh = R(R(shoulder, -swing - raise_fwd, X), sideways * side, Z)
        out.append(Part("cap_upper", sh, "wool", self.coat))
        el = R(T(sh, 0, -0.28, 0), bend, X)
        out.append(Part("cap_fore", el, "wool", self.coat))
        out.append(Part("cap_cuff", T(el, 0, -0.2, 0), "wool", tuple(c * 0.7 for c in self.coat)))
        hand = T(el, 0, -0.29, 0)
        out.append(Part("sphere", S(hand, 0.09, 0.1, 0.08), "skin"))
        return hand

    def parts(self):
        out = []
        mv, ph = self.moving, self.phase
        boots = (0.07, 0.06, 0.055)

        root = R(T(IDENTITY, *self.pos), self.yaw, Y)
        root = S(root, self.scale, self.scale, self.scale)
        bob = abs(math.sin(ph)) * 0.045 * mv + math.sin(self.time * 1.6) * 0.008
        hips = T(root, 0, 0.95 + bob, 0)

        # ---- legs ------------------------------------------------------------
        for side in (1, -1):                                       # +x = left, -x = right
            swing = math.sin(ph) * 0.55 * mv * side
            hip = R(T(hips, 0.1 * side, 0, 0), swing, X)
            out.append(Part("cap_thigh", hip, "wool", self.pants))
            bend = max(0.0, math.sin(ph + (0 if side > 0 else math.pi) + 1.2)) * 0.95 * mv
            knee = R(T(hip, 0, -0.44, 0), bend, X)
            out.append(Part("cap_shin", knee, "wool", self.pants))
            foot = R(T(knee, 0, -0.45, 0.04), -bend * 0.4, X)
            out.append(Part("box", S(T(foot, 0, -0.02, 0.03), 0.13, 0.11, 0.27), "wool", boots))

        # ---- torso + coat -------------------------------------------------------
        torso = R(hips, 0.06 + 0.16 * self.running, X)
        torso = R(torso, math.sin(ph) * 0.07 * mv, Y)
        out.append(Part("sphere", S(T(hips, 0, 0.02, 0), 0.34, 0.22, 0.24), "wool", self.coat))
        # the coat's skirt hangs from the waist and swings a little with the legs
        skirt = R(T(hips, 0, 0.08, 0), math.sin(ph * 2) * 0.03 * mv - 0.05 * self.running, X)
        out.append(Part("skirt", S(skirt, 1.0, 0.58, 0.82), "wool", self.coat))
        out.append(Part("torso", S(T(torso, 0, 0.0, 0), 0.4, 0.55, 0.27), "wool", self.coat))
        out.append(Part("sphere", S(T(torso, 0, 0.5, 0), 0.47, 0.17, 0.28), "wool", self.coat))  # shoulders
        for side in (1, -1):                                        # coat lapels / buttons line
            out.append(Part("box", S(T(torso, 0.04 * side, 0.3, 0.135), 0.05, 0.42, 0.02), "wool",
                            tuple(c * 0.6 for c in self.coat)))
        # scarf
        out.append(Part("cyl", S(T(torso, 0, 0.52, 0), 0.24, 0.12, 0.22), "wool", self.scarf))
        tail = R(T(torso, 0.06, 0.55, 0.11), 0.15 + math.sin(ph * 2) * 0.1 * mv + 0.2 * self.running, X)
        out.append(Part("box", S(T(tail, 0, -0.17, 0), 0.08, 0.34, 0.03), "wool", self.scarf))

        # ---- head -----------------------------------------------------------------
        neck = T(torso, 0, 0.6, 0)
        out.append(Part("cyl", S(neck, 0.1, 0.1, 0.1), "skin"))
        head = R(T(neck, 0, 0.17, 0), -0.15 * self.aim_pitch, X)
        out.append(Part("sphere", S(head, 0.2, 0.245, 0.215), "skin"))
        out.append(Part("sphere", S(T(head, 0, 0.035, -0.02), 0.215, 0.23, 0.225), "wool", self.hair))
        out.append(Part("sphere", S(T(head, 0, -0.03, -0.06), 0.2, 0.2, 0.15), "wool", self.hair))
        for sx in (-0.045, 0.045):
            out.append(Part("sphere", S(T(head, sx, 0.0, 0.1), 0.03, 0.025, 0.02), "white", (0.05, 0.04, 0.04)))

        # ---- arms --------------------------------------------------------------------
        left_sh = T(torso, 0.24, 0.5, 0)
        if self.wave > 0:
            hand = self._arm(out, left_sh, 0.0, 1, -0.6 + math.sin(self.time * 9) * 0.5 * self.wave,
                             raise_fwd=2.6 * self.wave, sideways=0.35 * self.wave)
        else:
            self._arm(out, left_sh, -math.sin(ph) * 0.5 * mv, 1, -0.2 - 0.4 * mv, sideways=0.1)
        right_sh = T(torso, -0.24, 0.5, 0)
        if self.has_flashlight:
            hand = self._arm(out, right_sh, 0.0, -1, -0.1, raise_fwd=math.pi / 2 - 0.2 + self.aim_pitch,
                             sideways=-0.12)
            torch = R(T(hand, 0, 0.0, 0.02), math.pi, X)
            out.append(Part("cyl", S(T(torch, 0, -0.08, 0), 0.06, 0.32, 0.06), "metal", (0.35, 0.35, 0.38)))
            out.append(Part("cyl", S(T(torch, 0, 0.2, 0), 0.085, 0.08, 0.085), "metal", (0.3, 0.3, 0.33)))
            glow = (1.0, 0.95, 0.7) if self.light_on else (0.05, 0.05, 0.05)
            out.append(Part("sphere", S(T(torch, 0, 0.28, 0), 0.13, 0.03, 0.13), "white", (0, 0, 0), glow))
            self.torch_tip = glm.vec3(T(torch, 0, 0.34, 0) * glm.vec4(0, 0, 0, 1))
        else:
            self._arm(out, right_sh, math.sin(ph) * 0.5 * mv, -1, -0.2 - 0.4 * mv, sideways=0.1)
        return out

    def head_position(self):
        return self.pos + glm.vec3(0, 1.7 * self.scale, 0)


class Wraith(Character):
    """The player: a floating black cloak with a hood (no face), holding a lantern.

    Hierarchy:
        root (position, facing, hover bob)
         └─ body (leans forward when moving)
             ├─ cloak + shoulders
             ├─ hood (no face)
             ├─ 10 tatter strips, each a CHAIN of 3 pieces (they trail and flutter)
             ├─ right sleeve ── forearm ── bony hand
             └─ left sleeve ── forearm ── hand ── LANTERN (hangs straight down, swings)
    """
    CLOAK = (0.07, 0.065, 0.07)        # black cloak
    CAPE = (0.15, 0.14, 0.16)          # the cape: a little lighter, so its folds catch the light

    # where the cape hangs from: an arc across the back of the shoulders (body space)
    CAPE_ARC = [(math.sin(a) * 0.31, 1.5, -math.cos(a) * 0.23) for a in np.linspace(-1.75, 1.75, 13)]

    def __init__(self, pos):
        super().__init__(pos)
        self.swing = 0.0                # lantern pendulum angle
        self.swing_vel = 0.0
        self.lantern_pos = glm.vec3(pos)
        arc = np.array(self.CAPE_ARC)
        width = float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())
        self.cape = Cloth(cols=13, rows=22, length=2.1, width_top=width, flare=2.6,
                          rng=np.random.default_rng(3), tatter=0.3)
        self.world = None               # set by the game: the cape needs the ground height
        self._cape_time = None

    @staticmethod
    def _body_ellipse(y):
        """Radii of the cloak cone at height y (body space), a bit larger so the cape rests ON it."""
        t = np.clip((y - 0.22) / 1.3, 0.0, 1.0)
        r = 0.42 + (0.21 - 0.42) * t + 0.06
        r = np.where(y > 1.62, 0.0, r)                     # above the shoulders: nothing to collide with
        return r, r * 0.82 + 0.02

    def update_cape(self, body):
        """Move the cape's top row with the shoulders and simulate the rest."""
        if self.world is None:
            return
        now = self.time
        dt = 0.0 if self._cape_time is None else min(now - self._cape_time, 0.05)
        self._cape_time = now
        bm = np.array(body, dtype=np.float64)               # numpy view: rows of the matrix
        anchors = np.array([[*p, 1.0] for p in self.CAPE_ARC]) @ bm.T
        if dt <= 0 and self.cape.pos is not None:
            return
        gust = math.sin(now * 0.7) * 0.6 + math.sin(now * 1.9) * 0.3
        wind = (0.35 + 0.35 * gust, 0.0, 0.15 + 0.2 * gust)
        air = getattr(self, "air", (0.0, 0.0, 0.0))                 # riding: the air rushing past
        wind = (wind[0] + air[0], wind[1] + air[1], wind[2] + air[2])
        self.cape.step(max(dt, 1e-3), anchors[:, :3], wind, np.linalg.inv(bm), bm,
                       self._body_ellipse, self.world.height)

    def parts(self):
        """Cached: built once per frame (it is asked for by the shadow pass AND the main pass)."""
        key = (self.time, self.light_on, self.pos.x, self.pos.z, self.yaw)
        if getattr(self, "_parts_key", None) == key:
            return self._parts
        self._parts = self._build_parts()
        self._parts_key = key
        return self._parts

    def _build_parts(self):
        out = []
        t, mv, run = self.time, self.moving, self.running
        cloak = self.CLOAK
        dark = tuple(c * 0.6 for c in cloak)
        hover = -0.17 + math.sin(t * 1.8) * 0.03                       # the cloak's hem brushes the ground
        root = R(T(IDENTITY, self.pos.x, self.pos.y + hover, self.pos.z), self.yaw, Y)
        body = R(root, 0.1 * mv + 0.14 * run, X)                         # lean into the movement

        # cloak (a cone hanging from the shoulders) + shoulders
        out.append(Part("cloak", S(T(body, 0, 0.22, 0), 1.0, 1.3, 0.82), "wool", cloak))
        out.append(Part("sphere", S(T(body, 0, 1.5, 0), 0.52, 0.22, 0.34), "wool", cloak))

        # hood with an empty dark face and two glowing eyes
        head = R(T(body, 0, 1.74, 0.02), -0.12 * self.aim_pitch + math.sin(t * 0.7) * 0.04, X)
        out.append(Part("sphere", S(T(head, 0, 0.02, -0.03), 0.38, 0.44, 0.4), "wool", cloak))
        # the hood drapes down the back and overhangs the face a little
        out.append(Part("sphere", S(R(T(head, 0, -0.12, -0.14), 0.5, X), 0.34, 0.5, 0.3), "wool", cloak))
        out.append(Part("sphere", S(T(head, 0, 0.13, 0.08), 0.36, 0.16, 0.3), "wool", cloak))

        # the long CAPE: a simulated cloth (cloth.py) hanging from the shoulders
        self.update_cape(body)
        if self.cape.pos is not None:
            out.append(Part(self.cape.upload(), IDENTITY, "wool", self.CAPE))

        # right arm hangs, sways
        sh = R(R(T(body, -0.25, 1.45, 0), 0.15 + math.sin(t * 1.3) * 0.08 - 0.2 * mv, X), -0.12, Z)
        out.append(Part("cap_sleeve", sh, "wool", cloak))
        el = R(T(sh, 0, -0.3, 0), -0.35, X)
        out.append(Part("cap_sleeve2", el, "wool", cloak))
        out.append(Part("sphere", S(T(el, 0, -0.33, 0), 0.09, 0.11, 0.09), "wool", dark))     # sleeve end

        # left arm holds the lantern out in front
        sh = R(R(T(body, 0.25, 1.45, 0), -0.35, X), 0.55, Z)       # arm held out to the side
        out.append(Part("cap_sleeve", sh, "wool", cloak))
        el = R(R(T(sh, 0, -0.3, 0), -0.6, X), -0.25, Z)
        out.append(Part("cap_sleeve2", el, "wool", cloak))
        hand = T(el, 0, -0.33, 0)
        out.append(Part("sphere", S(hand, 0.09, 0.1, 0.09), "wool", dark))

        # the lantern hangs STRAIGHT DOWN from the hand (gravity), whatever the arm does
        hp = glm.vec3(hand * glm.vec4(0, 0, 0, 1))
        lan = R(R(T(IDENTITY, *hp), self.yaw, Y), self.swing, X)
        lan = R(lan, math.sin(t * 2.1) * 0.05, Z)
        out.append(Part("cyl", S(T(lan, 0, -0.14, 0), 0.015, 0.14, 0.015), "metal", (0.3, 0.3, 0.32)))
        box = T(lan, 0, -0.3, 0)
        out.append(Part("cone", S(T(box, 0, 0.08, 0), 0.2, 0.08, 0.2), "metal", (0.25, 0.25, 0.27)))
        out.append(Part("box", S(T(box, 0, -0.1, 0), 0.17, 0.03, 0.17), "metal", (0.25, 0.25, 0.27)))
        for sx, sz in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            out.append(Part("box", S(T(box, sx * 0.075, -0.01, sz * 0.075), 0.018, 0.18, 0.018),
                            "metal", (0.25, 0.25, 0.27)))
        # warm glass: bright enough to BLOOM (glow) in post-processing
        flame = (2.6, 1.55, 0.6) if self.light_on else (0.04, 0.04, 0.04)
        out.append(Part("box", S(T(box, 0, -0.01, 0), 0.13, 0.15, 0.13), "white", (0.05, 0.05, 0.05), flame))
        self.lantern_pos = glm.vec3(box * glm.vec4(0, -0.01, 0, 1))
        self.torch_tip = self.lantern_pos
        return out

    def head_position(self):
        return self.pos + glm.vec3(0, 2.05, 0)


class Player(Wraith):
    WALK, RUN = 5.2, 9.0           # metres per second

    def __init__(self, pos):
        super().__init__(pos)
        self.stamina = 100.0
        self.battery = 100.0            # lantern oil
        self.splash = 0.0

    def update(self, dt, move_fwd, move_right, run, cam_yaw, cam_pitch, world):
        self.time += dt
        self.yaw = angle_lerp(self.yaw, cam_yaw, min(1.0, dt * 20))
        self.aim_pitch += (max(-0.6, min(0.7, cam_pitch)) - self.aim_pitch) * min(1.0, dt * 20)

        f = glm.vec3(math.sin(cam_yaw), 0, math.cos(cam_yaw))
        r = glm.vec3(-math.cos(cam_yaw), 0, math.sin(cam_yaw))        # = cross(forward, up)
        wish = f * move_fwd + r * move_right
        moving = glm.length(wish) > 0.01

        can_run = run and moving and move_fwd > 0 and self.stamina > 1
        if can_run:
            self.stamina = max(0.0, self.stamina - 16 * dt)     # about 6 s of running
        else:
            self.stamina = min(100.0, self.stamina + 12 * dt)
        speed = self.RUN if can_run else self.WALK
        in_water = world.in_water(self.pos.x, self.pos.z)
        if in_water:
            speed *= 0.55
        if moving:
            wish = glm.normalize(wish)
            new = self.pos + wish * speed * dt
            new = world.collide(new, 0.3)
            self.pos = glm.vec3(new.x, world.walk_height(new.x, new.z), new.z)
            self.phase += dt * speed * 1.5                      # hover/bob rhythm
        old_mv = self.moving
        self.moving += ((1.0 if moving else 0.0) - self.moving) * min(1.0, dt * 8)
        self.running += ((1.0 if can_run else 0.0) - self.running) * min(1.0, dt * 6)
        self.splash = 1.0 if (in_water and moving) else 0.0

        # lantern = a damped pendulum, pushed back when we speed up
        accel = (self.moving - old_mv) / max(dt, 1e-4) + self.running * 0.0
        self.swing_vel += (-12.0 * self.swing - 2.2 * self.swing_vel - accel * 0.35) * dt
        self.swing += self.swing_vel * dt
        self.swing = max(-0.7, min(0.7, self.swing + math.sin(self.time * 5.0) * 0.02 * self.moving))


# ======================================================================
# the creature - "the warden"
# ======================================================================
class Creature:
    """A GHOST: a 3.5 m tall floating spectre - a hooded skull with glowing eyes,
    very long bony arms with claws, and a long tattered robe that is a real
    simulated cloth (cloth.py).  It is drawn semi-transparent with a cold RIM
    GLOW (edges facing away from the camera light up, see scene.fs).

    It drifts towards the player, but FREEZES while the lantern's light is on
    it.  Hold the light on it long enough and it dissolves and re-appears far away.

    Hierarchy:  root (floats + bobs) -> body (leans towards you)
                  -> shoulders -> hood -> skull -> jaw, eyes
                  -> robe (cloth, hung from a ring at the shoulders)
                  -> left/right: upper arm -> forearm -> hand -> 4 claws
    """
    # the robe hangs from a ring round the shoulders, open at the front
    ROBE_ARC = [(math.sin(a) * 0.46, 2.45, -math.cos(a) * 0.36) for a in np.linspace(-2.8, 2.8, 16)]

    def __init__(self, pos, speed):
        self.pos = glm.vec3(pos)
        self.yaw = 0.0
        self.speed = speed
        self.phase = 0.0
        self.time = 0.0
        self.lit = 0.0                  # 0..1 how much it is lit right now
        self.burn = 0.0                 # seconds spent in the light
        self.fade = 1.0                 # 1 = visible, 0 = gone
        self.respawning = 0.0
        self.active = False
        self.delay = 0.0
        self.world = None
        arc = np.array(self.ROBE_ARC)
        width = float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())
        self.robe = Cloth(cols=16, rows=18, length=2.75, width_top=width, flare=2.3,
                          rng=np.random.default_rng(int(speed * 100) % 97), tatter=0.4, stiffness=5, drag=0.6)
        self._robe_time = None
        self.moved = 0.0                # how fast it moved last frame (for the lean)

    def update(self, dt, player, lit, world, rng):
        self.time += dt
        self.world = world
        if not self.active:
            self.delay -= dt
            if self.delay <= 0:
                self.active = True
            return

        if self.respawning > 0:         # dissolved: come back later, far away
            self.respawning -= dt
            self.fade = max(0.0, self.fade - dt * 1.5)
            if self.respawning <= 0:
                self.teleport_far(player, world, rng)
            return
        self.fade = min(1.0, self.fade + dt * 0.8)

        self.lit += ((1.0 if lit else 0.0) - self.lit) * min(1.0, dt * 10)
        to_player = player.pos - self.pos
        to_player.y = 0
        dist = glm.length(to_player)
        if dist > 0.01:
            self.yaw = angle_lerp(self.yaw, math.atan2(to_player.x, to_player.z), min(1.0, dt * 4))

        if lit:
            self.burn += dt
            if self.burn > 3.0:         # held in the light for 3 s -> it gives up for now
                self.burn = 0.0
                self.respawning = 6.0
            return                      # frozen: no movement at all
        self.burn = max(0.0, self.burn - dt * 0.5)

        speed = self.speed * (1.9 if dist > 28 else 1.0)          # catches up when far away
        step = glm.normalize(to_player) * speed * dt if dist > 0.01 else glm.vec3(0)
        # steer around trees: add a push away from nearby obstacles
        new = world.collide(self.pos + step, 0.45)
        self.pos = glm.vec3(new.x, world.walk_height(new.x, new.z), new.z)
        self.phase += dt * speed * 1.6

    def teleport_far(self, player, world, rng, dist=(32, 45)):
        for _ in range(200):
            a = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(*dist)
            x = player.pos.x + math.sin(a) * d
            z = player.pos.z + math.cos(a) * d
            lim = world.L - 3
            if abs(x) < lim and -lim < z < world.gate.z - 4:
                self.pos = glm.vec3(x, world.walk_height(x, z), z)
                break
        self.fade = 0.0
        self.lit = 0.0

    def distance_to(self, p):
        return math.hypot(self.pos.x - p.x, self.pos.z - p.z)

    def chest(self):
        return self.pos + glm.vec3(0, 1.8, 0)

    @staticmethod
    def _body_ellipse(y):
        r = np.where((y > 0.3) & (y < 2.5), 0.3 + 0.12 * np.clip((2.5 - y) / 2.2, 0, 1), 0.0)
        return r, r * 0.85

    def parts(self):
        """Cached per frame, like the wraith's."""
        key = (self.time, self.fade, self.lit, self.pos.x, self.pos.z)
        if getattr(self, "_parts_key", None) == key:
            return self._parts
        self._parts = self._build_parts()
        self._parts_key = key
        return self._parts

    def _build_parts(self):
        out = []
        bone, robe_col = (0.6, 0.58, 0.52), (0.22, 0.24, 0.29)
        jitter = self.lit * 0.05                                     # shudders in the light
        j = lambda k: math.sin(self.time * 47 + k) * jitter
        alpha = 0.9 * self.fade
        eye = (2.2, 0.35, 0.2) if self.lit < 0.5 else (2.4, 2.2, 2.0)    # red when hunting, white-hot when lit
        eye = tuple(c * self.fade for c in eye)
        t = self.time
        hover = 0.35 + 0.12 * math.sin(t * 1.3)
        root = R(T(IDENTITY, self.pos.x + j(1), self.pos.y + hover, self.pos.z + j(2)), self.yaw, Y)
        hunting = 0.0 if self.lit > 0.5 else 1.0
        body = R(root, 0.18 * hunting + 0.05 * math.sin(t * 0.8), X)             # leans towards you

        # the robe: a simulated cloth hung from the shoulders
        self._update_robe(body)
        if self.robe.pos is not None:
            out.append(Part(self.robe.upload(), IDENTITY, "cloth", robe_col, alpha=alpha))

        out.append(Part("sphere", S(T(body, 0, 2.47, -0.02), 0.95, 0.3, 0.6), "cloth", robe_col, alpha=alpha))
        # a tall POINTED hood (like a reaper's), open at the front: darkness, a skull, two eyes
        head = R(T(body, 0, 2.62, 0.04), -0.3 * hunting + math.sin(t * 0.9) * 0.12 + j(3) * 4, X)
        head = R(head, math.sin(t * 0.6) * 0.18, Z)                                 # tilted, uncanny
        hood = R(T(head, 0, -0.05, -0.08), -0.35, X)                                # the point leans back
        out.append(Part("cone", S(hood, 1.0, 0.8, 1.0), "cloth", robe_col, alpha=alpha))
        out.append(Part("sphere", S(T(head, 0, 0.3, 0.02), 0.5, 0.42, 0.5), "cloth", robe_col, alpha=alpha))
        out.append(Part("sphere", S(T(head, 0, 0.28, 0.2), 0.36, 0.42, 0.2), "white", (0, 0, 0), alpha=alpha))  # the dark face
        skull = T(head, 0, 0.26, 0.24)
        out.append(Part("sphere", S(skull, 0.24, 0.3, 0.2), "stone", bone, alpha=alpha))
        jaw = R(T(skull, 0, -0.2, 0.04), 0.25 + 0.2 * abs(math.sin(t * 1.7)) * hunting, X)   # the jaw hangs open
        out.append(Part("sphere", S(T(jaw, 0, -0.04, 0.03), 0.19, 0.12, 0.2), "stone", bone, alpha=alpha))
        for sx in (-0.085, 0.085):
            out.append(Part("sphere", S(T(skull, sx, 0.05, 0.22), 0.075, 0.07, 0.05), "white", (0, 0, 0), alpha=alpha))
            out.append(Part("sphere", S(T(skull, sx, 0.05, 0.25), 0.032, 0.032, 0.02), "white", (0, 0, 0), eye,
                            alpha=self.fade))
        # long bony arms: reaching for you while hunting, raised to shield the face in the light
        for side in (1, -1):
            reach = 1.25 * hunting + 0.25 * math.sin(t * 1.1 + side)
            shield = (1.0 - hunting)
            sh = R(T(body, 0.33 * side, 2.42, 0.02), -reach - 1.9 * shield, X)
            sh = R(sh, (0.18 + 0.5 * shield) * side, Z)
            out.append(Part("cap_sleeve2", S(sh, 1.15, 1.6, 1.15), "cloth", robe_col, alpha=alpha))
            el = R(T(sh, 0, -0.6, 0), -0.5 - 0.35 * math.sin(t * 1.4 + side) - 0.6 * shield, X)
            out.append(Part("cyl", S(T(el, 0, -0.85, 0), 0.04, 0.85, 0.04), "stone", bone, alpha=alpha))
            hand = T(el, 0, -0.86, 0)
            out.append(Part("sphere", S(hand, 0.07, 0.1, 0.05), "stone", bone, alpha=alpha))
            for k in range(4):                                                     # claws
                c = R(R(T(hand, (k - 1.5) * 0.03, -0.05, 0), (k - 1.5) * 0.16, Z), 0.35 + 0.2 * math.sin(t * 3 + k), X)
                out.append(Part("cyl", S(T(c, 0, -0.34, 0), 0.012, 0.34, 0.012), "stone", bone, alpha=alpha))
        return out

    def _update_robe(self, body):
        if self.world is None:
            return
        now = self.time
        dt = 0.0 if self._robe_time is None else min(now - self._robe_time, 0.05)
        self._robe_time = now
        if dt <= 0 and self.robe.pos is not None:
            return
        bm = np.array(body, dtype=np.float64)
        anchors = (np.array([[*p, 1.0] for p in self.ROBE_ARC]) @ bm.T)[:, :3]
        if self.fade < 0.02:                            # invisible (respawning): just follow along
            back = np.array([-math.sin(self.yaw), 0.0, -math.cos(self.yaw)])
            self.robe.reset(anchors, back, self.world.height)
            return
        wind = (0.5 + 0.4 * math.sin(now * 0.9), 0.15, 0.3 * math.sin(now * 1.3))
        self.robe.step(max(dt, 1e-3), anchors, wind, np.linalg.inv(bm), bm, self._body_ellipse, self.world.height)


# ======================================================================
# dragons circling the castle
# ======================================================================
class Dragon:
    """Hierarchical model: body -> neck chain -> head, body -> tail chain,
    body -> shoulder -> inner wing -> elbow -> outer wing.  The neck and tail
    are chains of segments; each one is rotated a little relative to the one
    before it, with a sine wave that moves along the chain."""

    def __init__(self, center, radius, height, speed, phase, scale=1.0):
        self.center = glm.vec3(center)
        self.radius, self.height, self.speed = radius, height, speed
        self.angle = phase
        self.scale = scale
        self.time = phase * 3
        self.pos = glm.vec3(center)
        self.heading = 0.0
        self.bank = 0.0

    def update(self, dt):
        self.time += dt
        self.angle += self.speed / self.radius * dt
        a = self.angle
        self.pos = self.center + glm.vec3(math.cos(a) * self.radius,
                                          self.height + math.sin(self.time * 0.4) * 6,
                                          math.sin(a) * self.radius * 0.7)
        vx, vz = -math.sin(a), math.cos(a) * 0.7                   # direction of flight
        self.heading = math.atan2(vx, vz) if self.speed > 0 else math.atan2(-vx, -vz)
        self.bank = -0.35 if self.speed > 0 else 0.35

    def parts(self, fog):
        """A heavy, solid body: overlapping segments make a continuous neck and tail
        (gaps between segments made it look like a skeleton), a deep chest and hips,
        tucked legs, and wide membrane wings stretched over finger bones."""
        out = []
        t = self.time
        skin = (0.2, 0.19, 0.21)
        belly = (0.3, 0.27, 0.25)
        P = lambda mesh, m, col=skin: out.append(Part(mesh, m, "creature", col, fog_scale=fog))
        root = R(R(T(IDENTITY, *self.pos), self.heading, Y), self.bank, Z)
        root = S(root, self.scale, self.scale, self.scale)
        flap = math.sin(t * 2.4)
        root = T(root, 0, -flap * 0.45, 0)                          # the body rises and falls with each beat
        # body: chest + belly/hips, overlapping
        P("sphere", S(T(root, 0, 0.1, 1.3), 2.5, 2.2, 4.0))
        P("sphere", S(T(root, 0, -0.35, 1.0), 2.1, 1.6, 3.2), belly)
        P("sphere", S(T(root, 0, 0.0, -1.6), 2.1, 1.9, 3.6))
        for k in range(5):                                          # spikes along the back
            P("cone", S(R(T(root, 0, 0.95 - k * 0.05, 2.0 - k * 1.0), -0.5, X), 0.22, 0.7, 0.35))

        # neck: 7 overlapping segments, thick at the shoulders, curving up then forward
        m = T(root, 0, 0.6, 2.9)
        for i in range(7):
            m = R(R(m, -0.1 + math.sin(t * 1.4 + i * 0.6) * 0.05 + (0.06 if i > 3 else 0), X),
                  math.sin(t * 0.8 + i * 0.5) * 0.06, Y)
            r = 1.25 - i * 0.09
            P("sphere", S(T(m, 0, 0, 0.5), r, r * 0.95, 1.9))
            m = T(m, 0, 0, 0.85)
        head = R(m, 0.3, X)
        P("sphere", S(T(head, 0, 0.05, 0.9), 0.95, 0.75, 2.0))                  # skull
        P("sphere", S(T(head, 0, 0.3, 0.4), 1.05, 0.55, 1.1))                   # brow
        jaw = R(T(head, 0, -0.25, 0.4), 0.18 + 0.1 * max(0.0, math.sin(t * 0.7)), X)
        P("sphere", S(T(jaw, 0, 0, 0.75), 0.72, 0.32, 1.65), belly)
        for sx in (-1, 1):
            horn = R(R(T(head, sx * 0.45, 0.5, 0.0), -2.3, X), sx * 0.3, Z)       # swept-back horns
            P("cone", S(horn, 0.28, 1.9, 0.28))
            out.append(Part("sphere", S(T(head, sx * 0.42, 0.28, 1.25), 0.12, 0.08, 0.12), "white", (0, 0, 0),
                            (2.4, 0.9, 0.2), fog_scale=fog))                        # glowing eyes

        # tail: 10 overlapping, tapering segments with a wave running down it
        m = T(root, 0, -0.1, -3.4)
        for i in range(10):
            m = R(R(m, math.sin(t * 1.7 - i * 0.6) * 0.13, Y), 0.03, X)
            r = 1.45 * (1 - i / 11) + 0.12
            P("sphere", S(T(m, 0, 0, -0.55), r, r * 0.9, 2.1))
            m = T(m, 0, 0, -1.0)
        P("cone", S(R(T(m, 0, 0, -0.2), -math.pi / 2, X), 0.9, 1.4, 0.18))     # spade tip

        # hind legs tucked under the belly while flying
        for sx in (-1, 1):
            hip = R(T(root, sx * 1.1, -0.6, -1.6), 0.9, X)
            P("cap_thigh", S(hip, 4.0, 3.0, 4.0))
            shin = R(T(hip, 0, -1.3, 0), -1.6, X)
            P("cap_shin", S(shin, 2.6, 2.4, 2.6))
            for k in (-1, 0, 1):
                c = R(T(shin, k * 0.12, -1.1, 0), 0.6, X)
                P("cone", S(c, 0.06, 0.5, 0.06))

        # wings: arm -> forearm -> three long finger bones, membranes stretched between
        for s in (1, -1):
            beat = flap * 0.75
            sh = R(T(root, s * 1.6, 0.9, 1.8), s * beat, Z)
            arm = R(sh, -s * math.pi / 2, Z)
            P("cyl", S(arm, 0.5, 4.2, 0.5))
            P("wing_in", S(sh, s * 4.4, 1, 2.6))
            el = R(R(T(sh, s * 4.2, 0, 0), s * beat * 0.7, Z), -s * 0.3, Y)
            arm2 = R(el, -s * math.pi / 2, Z)
            P("cyl", S(arm2, 0.36, 3.8, 0.36))
            wrist = T(el, s * 3.8, 0, 0)
            for k, (yaw, length) in enumerate(((0.1, 6.0), (0.55, 5.6), (1.0, 4.6))):
                f = R(R(wrist, -s * yaw, Y), s * beat * 0.25, Z)
                P("cyl", S(R(f, -s * math.pi / 2, Z), 0.16, length, 0.16))
            P("wing_out", S(R(el, 0.0, Y), s * 9.0, 1, 4.4))
            P("cone", S(R(T(wrist, 0, 0.1, 0.25), -0.9, X), 0.16, 0.7, 0.16))   # thumb claw
        return out
