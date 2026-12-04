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
    __slots__ = ("mesh", "matrix", "texture", "tint", "emission", "alpha", "fog_scale", "flow")

    def __init__(self, mesh, matrix, texture, tint=(1, 1, 1), emission=(0, 0, 0), alpha=1.0, fog_scale=1.0,
                 flow=None):
        self.mesh, self.matrix, self.texture = mesh, matrix, texture
        self.tint, self.emission, self.alpha = tint, emission, alpha
        self.fog_scale = fog_scale
        self.flow = flow                # (ripple, top height, trail vec3): cloth waves in the shader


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

    MESHES = None

    @classmethod
    def load_meshes(cls, white_texture):
        import models
        cls.MESHES = {n: models.get("wraith_" + n, white_texture, keep_origin=True).parts[0][0]
                      for n in ("robe", "hood", "sleeve_upper", "sleeve_lower", "hand")}
        # Sketchfab models prepared in Blender (tools/blender/prep_model.py, credits in CREDITS.md):
        #   the old oil lantern, origin = the top of its carrying handle (it hangs from there)
        #   the skull inside the hood (from "Grim Reaper_01"), origin = its centre
        cls.LANTERN = [(mesh, mat.albedo) for mesh, mat in models.get("lantern_game", white_texture, keep_origin=True).parts]
        # two other BODIES to try (K switches): whole statues of a hooded figure, faceless
        cls.BODIES = {}
        for name in ("wraith_mantle", "wraith_shadow"):
            cls.BODIES[name] = [(mesh, mat.albedo) for mesh, mat in models.get(name, white_texture, keep_origin=True).parts]

    # body style: "classic" (our Blender pieces + the cloth cape), "mantle" (the long black
    # mantle from Grim Reaper_01), "shadow" (the ragged Shadow Wraith).  For the two
    # imported statues: where to shift the model so the hood is over the root, where the
    # darkness in the hood goes, and the hand the lantern hangs from (model space, metres).
    STYLES = ["classic", "mantle", "shadow"]
    STATUE = {
        "mantle": dict(model="wraith_mantle", shift=(0.04, -0.12, -0.85), void=(-0.04, 2.0, 0.95, 0.13, 0.17, 0.1),
                       hand=(-0.5, 1.53, 1.41), tint=(0.5, 0.48, 0.5)),
        "shadow": dict(model="wraith_shadow", shift=(0.0, 0.25, 0.0), void=(0.0, 1.82, 0.07, 0.11, 0.14, 0.08),
                       hand=(0.36, 0.7, 0.02), tint=(0.42, 0.42, 0.46), scale=1.3, flow=(0.05, 1.55)),
    }
    style = "shadow"

    # where the cape hangs from: an arc across the back of the shoulders (body space)
    CAPE_ARC = [(math.sin(a) * 0.31, 1.5, -math.cos(a) * 0.23) for a in np.linspace(-1.75, 1.75, 26)]

    def __init__(self, pos):
        super().__init__(pos)
        self.swing = 0.0                # lantern pendulum angle
        self.swing_vel = 0.0
        self.lantern_pos = glm.vec3(pos)
        arc = np.array(self.CAPE_ARC)
        width = float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())
        self.cape = Cloth(cols=26, rows=24, length=2.1, width_top=width, flare=2.6,
                          rng=np.random.default_rng(3), tatter=0.12)     # only the hem is feathered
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
                       self._body_ellipse, getattr(self.world, "surface", self.world.height))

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

        if self.style != "classic":
            return self._build_statue(out, root, body, t)
        W = self.MESHES                                                  # Blender-made pieces (tools/blender/wraith.py)
        bone = (0.2, 0.19, 0.18)
        # the robe (pleated, torn hem) + shoulders
        out.append(Part(W["robe"], body, "wool", cloak))
        out.append(Part("sphere", S(T(body, 0, 1.5, 0), 0.52, 0.22, 0.34), "wool", cloak))

        # the hood: a shell with a deep opening; inside only darkness
        head = R(T(body, 0, 1.74, 0.02), -0.12 * self.aim_pitch + math.sin(t * 0.7) * 0.04, X)
        out.append(Part(W["hood"], head, "wool", cloak))
        out.append(Part("sphere", S(T(head, 0, 0.03, -0.02), 0.26, 0.32, 0.3), "white", (0, 0, 0)))
        # no face at all: only darkness inside the hood

        # the long CAPE: a simulated cloth (cloth.py) hanging from the shoulders
        self.update_cape(body)
        if self.cape.pos is not None:
            out.append(Part(self.cape.upload(), IDENTITY, "wool", self.CAPE))

        # right arm hangs, sways: upper sleeve -> wide bell sleeve -> bony hand
        sh = R(R(T(body, -0.25, 1.45, 0), 0.15 + math.sin(t * 1.3) * 0.08 - 0.2 * mv, X), -0.12, Z)
        out.append(Part(W["sleeve_upper"], sh, "wool", cloak))
        el = R(T(sh, 0, -0.3, 0), -0.35, X)
        out.append(Part(W["sleeve_lower"], el, "wool", cloak))
        out.append(Part(W["hand"], R(T(el, 0, -0.3, 0.0), 0.2, X), "stone", bone))

        # left arm holds the lantern out in front
        sh = R(R(T(body, 0.25, 1.45, 0), -0.35, X), 0.55, Z)       # arm held out to the side
        out.append(Part(W["sleeve_upper"], sh, "wool", cloak))
        el = R(R(T(sh, 0, -0.3, 0), -0.6, X), -0.25, Z)
        out.append(Part(W["sleeve_lower"], el, "wool", cloak))
        hand = T(el, 0, -0.33, 0)
        out.append(Part(W["hand"], R(T(el, 0, -0.27, 0), 0.5, X), "stone", bone))   # gripping the lantern's ring

        # the lantern hangs STRAIGHT DOWN from the hand (gravity), whatever the arm does
        self._lantern(out, glm.vec3(hand * glm.vec4(0, 0, 0, 1)), t)
        return out

    def _lantern(self, out, hp, t):
        """The old oil lantern hanging from point hp, swinging like a pendulum."""
        lan = R(R(T(IDENTITY, *hp), self.yaw, Y), self.swing, X)
        lan = R(lan, math.sin(t * 2.1) * 0.05, Z)
        lan = T(lan, 0, 0.02, 0)                             # the handle's top sits in the bony fingers
        for mesh, tex in self.LANTERN:                       # the old oil lantern (Sketchfab model)
            out.append(Part(mesh, lan, tex, (0.75, 0.68, 0.6)))
        # the flame inside the glass: bright enough to BLOOM (glow) in post-processing,
        # with a soft flicker; a dim warm glass around it
        box = T(lan, 0, -0.29, 0)
        flick = 1.0 + 0.08 * math.sin(t * 13.0) + 0.05 * math.sin(t * 29.0)
        flame = (2.8 * flick, 1.6 * flick, 0.6 * flick) if self.light_on else (0.0, 0.0, 0.0)
        out.append(Part("sphere", S(T(box, 0, -0.005, 0), 0.016, 0.034, 0.016), "white", (0.05, 0.05, 0.05), flame))
        glass = (0.5 * flick, 0.27 * flick, 0.08 * flick) if self.light_on else (0.01, 0.01, 0.01)
        out.append(Part("sphere", S(box, 0.042, 0.048, 0.042), "white", (0.08, 0.07, 0.06), glass, alpha=0.45))
        self.lantern_pos = glm.vec3(box * glm.vec4(0, 0, 0, 1))
        self.torch_tip = self.lantern_pos

    def _build_statue(self, out, root, body, t):
        """One of the imported bodies: the whole figure is ONE model (it floats, bobs and
        leans with the hierarchy above), an empty black hood, the lantern in its hand."""
        st = self.STATUE[self.style]
        k = st.get("scale", 1.0)
        bob = math.sin(t * 1.6) * 0.07                                   # it HOVERS: a slow rise and fall
        m = S(T(body, st["shift"][0], st["shift"][1] + bob, st["shift"][2]), k, k, k)
        m = R(m, math.sin(t * 0.9) * 0.03, Z)                           # and drifts a little from side to side
        flow = None
        if "flow" in st:
            ripple, top = st["flow"]
            trail = (0.0, 0.12 * self.moving + 0.1 * self.running, -(0.35 * self.moving + 0.3 * self.running))
            flow = (ripple * (1.0 + 0.6 * self.moving), top, trail)
        for mesh, tex in self.BODIES[st["model"]]:
            out.append(Part(mesh, m, tex, st["tint"], flow=flow))
        vx, vy, vz, sx, sy, sz = st["void"]
        out.append(Part("sphere", S(T(m, vx, vy, vz), sx, sy, sz), "white", (0, 0, 0)))
        self.cape.pos = None                                 # (no cloth cape on these)
        self._lantern(out, glm.vec3(m * glm.vec4(*st["hand"], 1)), t)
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

        if self.respawning > 0:         # dissolved: it will APPEAR again somewhere near you
            self.respawning -= dt
            self.fade = max(0.0, self.fade - dt * 2.5)
            if self.respawning <= 0:
                self.mode, self.timer = "hidden", float(rng.uniform(1.0, 3.5))
            return

        self.lit += ((1.0 if lit else 0.0) - self.lit) * min(1.0, dt * 10)
        to_player = player.pos - self.pos
        to_player.y = 0
        dist = glm.length(to_player)
        mode = getattr(self, "mode", "hidden" if self.fade < 0.05 else "still")
        self.timer = getattr(self, "timer", 0.0) - dt
        self.just_appeared = False

        # it does not WALK to you.  It is somewhere else, then suddenly it is THERE:
        #   hidden -> appear (fades in fast) -> still (stares) -> lunge (a sudden dash) -> still ...
        if getattr(self, "chaser", False):
            mode = self._chaser(dt, mode, player, world, rng, lit, dist, to_player)
        elif mode == "hidden":
            self.fade = max(0.0, self.fade - dt * 4)
            if self.timer <= 0 and self.appear_near(player, world, rng):
                mode, self.timer = "appear", 0.35
                self.just_appeared = True
        elif mode == "appear":
            self.fade = min(1.0, self.fade + dt / 0.35)
            if self.timer <= 0:
                mode, self.timer = "still", float(rng.uniform(0.8, 2.0))
                self.lunges = 0
        elif dist > 30:                                              # you got away: it vanishes...
            mode, self.timer = "hidden", float(rng.uniform(2.0, 5.0))
        elif mode == "still":
            self.fade = min(1.0, self.fade + dt * 3)
            if self.timer <= 0 and not lit:
                if getattr(self, "lunges", 0) >= 3 and rng.random() < 0.5:
                    mode, self.timer = "hidden", float(rng.uniform(0.6, 2.0))   # ...and comes back elsewhere
                else:
                    mode, self.timer = "lunge", float(rng.uniform(0.3, 0.55))
                    self.lunges = getattr(self, "lunges", 0) + 1
        elif mode == "lunge":
            if lit or self.timer <= 0:
                mode, self.timer = "still", float(rng.uniform(0.7, 2.2))
            elif dist > 0.01:
                step = glm.normalize(to_player) * self.speed * 2.6 * dt  # a sudden, fast dash
                new = world.collide(self.pos + step, 0.45)
                self.pos = glm.vec3(new.x, world.walk_height(new.x, new.z), new.z)
        self.mode = mode

        if dist > 0.01 and mode != "hidden":                         # the head snaps round, it does not turn smoothly
            want = math.atan2(to_player.x, to_player.z)
            if abs((want - self.yaw + math.pi) % (2 * math.pi) - math.pi) > 0.35:
                self.yaw = want
        if lit and mode in ("still", "lunge"):
            self.burn += dt
            if self.burn > 3.0:         # held in the light for 3 s -> it vanishes for now
                self.burn = 0.0
                self.respawning = float(rng.uniform(5, 9))
        else:
            self.burn = max(0.0, self.burn - dt * 0.5)

    CHASE_SPEED = 7.4            # faster than walking (5.2), slower than running (9.0): RUN

    def _chaser(self, dt, mode, player, world, rng, lit, dist, to_player):
        """A CHASER: it appears FAR away where you can see it, stares... then flies straight
        at you.  Your light only slows it.  It gives up when you are far or after a while."""
        if mode == "hidden":
            self.fade = max(0.0, self.fade - dt * 3)
            if self.timer <= 0 and self.appear_far(player, world, rng):
                mode, self.timer = "appear", 1.0
                self.just_appeared = True
        elif mode == "appear":                                       # fades in slowly... watching you
            self.fade = min(1.0, self.fade + dt / 1.0)
            if self.timer <= 0:
                mode, self.timer = "chase", 14.0
        elif mode == "chase":
            self.fade = min(1.0, self.fade + dt * 2)
            if self.timer <= 0 or dist > 40:                         # lost you: gone, comes back later
                mode, self.timer = "hidden", float(rng.uniform(8, 16))
            elif dist > 0.01:
                speed = self.CHASE_SPEED * (0.45 if lit else 1.0)
                step = glm.normalize(to_player) * speed * dt
                new = world.collide(self.pos + step, 0.45)
                self.pos = glm.vec3(new.x, world.walk_height(new.x, new.z), new.z)
        else:
            mode, self.timer = "hidden", float(rng.uniform(4, 9))
        return mode

    def appear_far(self, player, world, rng):
        """Choose a spot 22-32 m away, mostly IN FRONT or beside you - so you see it come."""
        for _ in range(80):
            a = player.yaw + rng.uniform(-1.4, 1.4)
            d = rng.uniform(22, 32)
            x, z = player.pos.x + math.sin(a) * d, player.pos.z + math.cos(a) * d
            lim = world.L - 3
            if not (abs(x) < lim and -lim < z < world.gate.z - 4):
                continue
            q = world.collide(glm.vec3(x, 0, z), 0.6)
            if abs(q.x - x) + abs(q.z - z) > 0.01:
                continue
            self.pos = glm.vec3(x, world.walk_height(x, z), z)
            self.yaw = math.atan2(player.pos.x - x, player.pos.z - z)
            return True
        return False

    def appear_near(self, player, world, rng):
        """Choose a spot 7-13 m from the player - most often BEHIND or beside it."""
        for _ in range(60):
            behind = rng.random() < 0.65
            a = player.yaw + math.pi + rng.uniform(-1.3, 1.3) if behind else player.yaw + rng.uniform(-0.9, 0.9)
            d = rng.uniform(7, 13)
            x, z = player.pos.x + math.sin(a) * d, player.pos.z + math.cos(a) * d
            lim = world.L - 3
            if not (abs(x) < lim and -lim < z < world.gate.z - 4):
                continue
            q = world.collide(glm.vec3(x, 0, z), 0.6)
            if abs(q.x - x) + abs(q.z - z) > 0.01:                    # inside a tree or a wall
                continue
            if world.in_water(x, z) and rng.random() < 0.5:
                continue
            self.pos = glm.vec3(x, world.walk_height(x, z), z)
            self.yaw = math.atan2(player.pos.x - x, player.pos.z - z)
            return True
        return False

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

    MESHES = None

    @classmethod
    def load_meshes(cls, white_texture):
        import models
        cls.MESHES = {n: models.get("ghost_reaper_" + n, white_texture, keep_origin=True).parts[0][0]
                      for n in ("body", "void", "arm", "hand")}
        # THE HARVESTER: the Sketchfab "Ghostly Reaper" (prepared in Blender with
        # tools/blender/prep_model.py: 20k triangles, 3 m tall, origin at its feet)
        cls.HARVESTER = [(mesh, mat.albedo) for mesh, mat in models.get("harvester_game", white_texture, keep_origin=True).parts]

    def _build_parts(self):
        """A HARVESTER: the lord's soul collector, a tall hunched reaper with a scythe
        (Sketchfab model).  Hierarchy: root (floats, bobs, sways, turns to you) -> body
        (leans in while it hunts, rears back in your light) -> two ember eyes in the hood.
        In the light it SHUDDERS (a fast jitter) - it hates the lantern."""
        out = []
        robe = (0.05, 0.05, 0.06)                                    # DARK: a shadow you can see through
        jitter = self.lit * 0.05                                     # shudders in the light
        j = lambda k: math.sin(self.time * 47 + k) * jitter
        alpha = 0.78 * self.fade
        t = self.time
        hunting = 0.0 if self.lit > 0.5 else 1.0
        hover = 0.25 + 0.14 * math.sin(t * 1.2) + (0.35 if getattr(self, "mode", "") == "chase" else 0.0)
        root = R(T(IDENTITY, self.pos.x + j(1), self.pos.y + hover, self.pos.z + j(2)), self.yaw, Y)
        lean = 0.1 * hunting - 0.18 * (1.0 - hunting) + 0.04 * math.sin(t * 0.8)
        body = S(R(R(root, lean, X), 0.04 * math.sin(t * 0.6), Z), 1.15, 1.15, 1.15)
        chase = 1.0 if getattr(self, "mode", "") == "chase" else 0.0
        flow = (0.05 + 0.04 * chase, 2.0, (0.0, 0.25 * chase, -0.7 * chase))   # the robe streams out behind it
        for mesh, tex in self.HARVESTER:
            out.append(Part(mesh, body, tex, robe, alpha=alpha, flow=flow))
        glint = (0.5 + 0.5 * hunting) * self.fade * (0.75 + 0.25 * math.sin(t * 2.3))
        for sx in (-0.05, 0.05):                                     # two ember eyes deep in the hood
            out.append(Part("sphere", S(T(body, 0.2 + sx, 2.52, 0.62), 0.03, 0.018, 0.012), "white", (0, 0, 0),
                            (glint * 3.0, glint * 0.55, glint * 0.25), alpha=self.fade))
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
            self.robe.reset(anchors, back, getattr(self.world, "surface", self.world.height))
            return
        wind = (0.5 + 0.4 * math.sin(now * 0.9), 0.15, 0.3 * math.sin(now * 1.3))
        self.robe.step(max(dt, 1e-3), anchors, wind, np.linalg.inv(bm), bm, self._body_ellipse, getattr(self.world, "surface", self.world.height))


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

    MESHES = None                    # the Blender-made pieces (tools/blender/dragon.py), loaded once

    @classmethod
    def load_meshes(cls, white_texture):
        import models
        get = lambda n: models.get(n, white_texture, keep_origin=True).parts[0][0]
        cls.MESHES = {n: get("dragon_" + n) for n in ("body", "wing_in", "wing_out", "wing_in_r", "wing_out_r")}

    def parts(self, fog):
        """HIERARCHY: body -> shoulder joint -> inner wing -> elbow joint -> outer wing.
        Five meshes made in Blender (one solid body with neck, head, legs and tail;
        wings stretched over finger bones).  Only the wing joints move: a few draw calls."""
        m = self.MESHES
        t = self.time
        skin = (0.75, 0.72, 0.76)
        flap = math.sin(t * 2.4)
        root = R(R(T(IDENTITY, *self.pos), self.heading, Y), self.bank, Z)
        root = S(root, self.scale, self.scale, self.scale)
        root = T(root, 0, -flap * 0.45, 0)                       # the body rises and falls with each beat
        root = R(root, 0.06 * flap, X)                           # ...and pitches a little
        out = [Part(m["body"], root, "creature", skin, fog_scale=fog)]
        for s, suffix in ((1, ""), (-1, "_r")):
            beat = flap * 0.7
            sh = R(R(T(root, s * 1.3, 1.6, 0.8), s * beat, Z), s * 0.15, Y)          # shoulder joint
            out.append(Part(m["wing_in" + suffix], sh, "creature", skin, fog_scale=fog))
            el = R(T(sh, s * 5.5, 0.0, 0.4), s * (beat * 0.6 - 0.12), Z)          # wrist joint
            out.append(Part(m["wing_out" + suffix], el, "creature", skin, fog_scale=fog))
        return out
