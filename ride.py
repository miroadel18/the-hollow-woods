"""ride.py - THE CROSSING: the trailer ride between Chapter I and Chapter II.

The wraith rides an open trailer along an old mountain railway: a ledge cut
into the cliffs, a long stone bridge over the fog-filled gorge, another
ledge, and a second bridge that collapses behind you, to the foot of the
castle's mountain.  You can look around freely but cannot leave the trailer.

Graphics ideas used here:
  * the TRACK is a Catmull-Rom spline resampled by ARC LENGTH, so the trailer
    moves at a true speed in metres per second; the trailer's matrix is built
    from the spline's tangent (yaw + pitch) and its curvature (the bank in turns)
  * HIERARCHY: the player stands ON the trailer: player = trailer matrix x offset
  * the bridge pieces that fall are separate meshes with their own matrices
    (falling + tumbling = translation x rotation around their own centre)
  * the dragon that flies over casts an ANALYTIC "BLOB" SHADOW computed in the
    fragment shader (lighting.glsl), so it lands on whatever is under it
  * DEMENTOR-like figures: their robes are cloth simulations (cloth.py), with
    an upward "underwater" drift; only the nearest few are simulated
  * a scripted timeline (events at distances along the track), narration captions
"""
import math

import glm
import numpy as np

import meshes as M
from characters import Part, Dragon
from cloth import Cloth
from world import World, T, UP

IDENTITY = glm.mat4(1.0)
X, Y, Z = glm.vec3(1, 0, 0), glm.vec3(0, 1, 0), glm.vec3(0, 0, 1)

# (x, y, z, kind)  kind: L = ledge on the mountainside, B = bridge over the gorge
CONTROL = [
    (110, 0.0, -160, "L"), (110, 0.0, -125, "L"), (116, 0.5, -60, "L"), (114, 1.0, 0, "L"),
    (100, 1.5, 32, "L"), (76, 2.0, 43, "B"), (20, 2.5, 51, "B"), (-40, 3.0, 47, "B"),
    (-80, 3.5, 54, "L"), (-108, 4.0, 86, "L"), (-112, 4.5, 125, "L"), (-95, 5.0, 158, "L"),
    (-68, 5.5, 176, "B"), (-10, 6.0, 188, "B"), (40, 6.5, 193, "L"), (66, 7.0, 197, "L"),
]

# what the spirit says during the ride: (distance in metres along the track, text)
# PLACEHOLDER lines - the real story is written at the end of the project
NARRATION = [
    (12, "The flames you carry are warm with my memory... Can you hear me, little lantern?"),
    (75, "Good. Then listen. This line once carried the living up to the castle."),
    (150, "Now it carries only the lost. Like you. Like me."),
    (225, "Look north, through the fog. There it is... my prison."),
    (330, "They are watching you. Do not look at them for long."),
    (430, "They were travellers once. The castle took their faces, then their names."),
    (520, "This bridge remembers every weight it carried. It will not hold yours for long."),
    (640, "We are close now. When we stop... speak to me. I will hear you."),
]


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ======================================================================
class Track:
    """A Catmull-Rom spline through the control points, resampled every 'step'
    metres of ARC LENGTH (so index * step = distance along the track)."""

    def __init__(self, ctrl, step=0.5):
        pts = np.array([c[:3] for c in ctrl], float)
        kinds = [c[3] for c in ctrl]
        P = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
        dense, dkind = [], []
        for i in range(1, len(P) - 2):
            p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
            for t in np.linspace(0, 1, 80, endpoint=False):
                t2, t3 = t * t, t * t * t
                dense.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
                dkind.append(kinds[i - 1])
        dense.append(P[-2]); dkind.append(kinds[-1])
        dense = np.array(dense)
        seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(cum[-1])
        self.step = step
        s = np.arange(0, self.length, step)
        self.p = np.column_stack([np.interp(s, cum, dense[:, k]) for k in range(3)])
        idx = np.clip(np.searchsorted(cum, s) - 1, 0, len(dkind) - 1)
        self.kind = [dkind[i] for i in idx]
        d = np.gradient(self.p, axis=0)
        self.t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        heading = np.unwrap(np.arctan2(self.t[:, 0], self.t[:, 2]))
        self.heading = heading
        self.curv = np.gradient(heading) / step                       # turning rate: radians per metre

    def i(self, s):
        return int(np.clip(s / self.step, 0, len(self.p) - 1))

    def pos(self, s):
        f = np.clip(s / self.step, 0, len(self.p) - 1.001)
        i = int(f)
        a = f - i
        q = self.p[i] * (1 - a) + self.p[min(i + 1, len(self.p) - 1)] * a
        return glm.vec3(*q)

    def fwd(self, s):
        return glm.vec3(*self.t[self.i(s)])

    def yaw(self, s):
        return float(self.heading[self.i(s)])

    def ranges(self, kind):
        """[(s_start, s_end)] of every stretch of the given kind."""
        out, start = [], None
        for k, kd in enumerate(self.kind + ["#"]):
            if kd == kind and start is None:
                start = k
            elif kd != kind and start is not None:
                out.append((start * self.step, (k - 1) * self.step))
                start = None
        return out


# ======================================================================
class RideWorld(World):
    """The scenery of the ride.  Uses World's helpers (materials, merging into
    batches, shadow chunks, the castle backdrop) but builds its own things."""

    def __init__(self, cfg, textures):
        self.cfg, self.tex = cfg, textures
        self.L = cfg["half_size"]
        self.amp = 0.0
        self.water_level = None
        self.rng = np.random.default_rng(cfg["seed"])
        self.extent = 600
        self.circles, self.boxes, self.canopies, self.clear, self.flat_spots = [], [], [], [], []
        self.tree_circles = set()
        self.items, self.point_lights, self.batches, self.shadow_chunks = [], [], [], []
        self.backdrop, self.props, self.grave_spots, self.fires, self.sticks = [], [], [], [], []
        self.parts, self.corner_spots = {}, {}
        self.gate_open, self.gate_unlocked = 0.0, False
        self.water, self.cabin = None, None
        self.gate = glm.vec3(0, 0, 0)                 # only used to place the castle (castle_distance north)
        self.track = Track(CONTROL)
        self.spawn = self.track.pos(4.0)
        self.deck_y = self.spawn.y
        self.falling = []                             # pieces of the bridge that will collapse
        tr = self.track
        b2 = tr.ranges("B")[1]
        self.collapse = (b2[0] + 25.0, b2[1] - 4.0)
        self._build_track()
        self._build_ledges()
        self._build_bridges()
        self._build_stations()
        self._build_backdrop()
        self._finish()

    # ---- what the game asks a world for -------------------------------------
    def height(self, x, z):
        """Only the trailer's floor matters (the cape and the camera use it)."""
        return np.full_like(np.asarray(x, float), self.deck_y)

    def camera_blocked(self, pts):
        return np.zeros(len(pts), bool)

    def collide(self, pos, radius):
        return glm.vec3(pos)

    def door_matrices(self):
        return []

    def passed_gate(self, pos):
        return False

    # ---- building helpers --------------------------------------------------
    def frame(self, s):
        """Matrix at distance s: origin on the track bed, +z along the track."""
        p = self.track.pos(s)
        return glm.rotate(T(p.x, p.y, p.z), self.track.yaw(s), UP)

    def outward(self, s):
        """+1 or -1: which local x side points away from the gorge (towards the mountain)."""
        p = self.track.pos(s)
        radial = glm.vec3(p.x, 0, p.z)
        left = glm.vec3(math.cos(self.track.yaw(s)), 0, -math.sin(self.track.yaw(s)))  # local +x
        return 1.0 if glm.dot(radial, left) > 0 else -1.0

    def _in_collapse(self, s):
        return self.collapse[0] <= s <= self.collapse[1]

    def _build_track(self):
        tr, rng = self.track, self.rng
        s = 0.0
        while s < tr.length - 1.0:
            m = self.frame(s)
            if not self._in_collapse(s):
                self.add("old_wood", M.transform(M.box(2.5, 0.14, 0.26, uv_scale=0.6),
                                                 glm.rotate(T(0, 0.07, 0, m), float(rng.uniform(-0.05, 0.05)), UP)))
            s += 0.9
        s = 0.0
        while s < tr.length - 2.0:
            for side in (-0.72, 0.72):
                a = self.frame(s) * glm.vec4(side, 0.2, 0, 1)
                b = self.frame(s + 2.0) * glm.vec4(side, 0.2, 0, 1)
                geo = M.segment(glm.vec3(a), glm.vec3(b), 0.055, 0.055, 6)
                if self._in_collapse(s):
                    self._add_falling(geo, s, "iron")
                else:
                    self.add("iron", geo)
            s += 2.0

    def _add_falling(self, geo, s, material):
        """Geometry that will break off and fall: grouped into 7 m pieces."""
        key = int((s - self.collapse[0]) // 7)
        while len(self.falling) <= key:
            s0 = self.collapse[0] + len(self.falling) * 7 + 3.5
            self.falling.append(dict(geos={}, s=s0, centre=self.track.pos(s0), t=-1.0,
                                     spin=glm.normalize(glm.vec3(*self.rng.uniform(-1, 1, 3))),
                                     delay=float(self.rng.uniform(0.0, 0.5))))
        self.falling[key]["geos"].setdefault(material, []).append(geo)

    def _build_ledges(self):
        """Where the track runs along the mountainside: a rock shelf, a broken wall of
        rock on the mountain side, and big rock masses behind it."""
        tr, rng = self.track, self.rng
        for s0, s1 in tr.ranges("L"):
            s = s0
            while s < s1:
                m = self.frame(s)
                o = self.outward(s)
                p = tr.pos(s)
                self.add("stone", M.transform(M.box(4.0, 0.35, 4.2, uv_scale=0.4), T(0, -0.17, 0, m)))   # track bed
                self.add("stone", M.transform(M.box(13.0, 30.0, 4.4, uv_scale=0.08), T(o * 4.0, -15.4, 0, m)))  # shelf
                if rng.random() < 0.85:                                     # the cliff wall
                    h = float(rng.uniform(5, 16))
                    w = glm.rotate(T(o * float(rng.uniform(8.0, 10.5)), h / 2 - 1.0, 0, m), float(rng.uniform(-0.2, 0.2)), UP)
                    self.add("stone", M.transform(M.box(float(rng.uniform(3, 6)), h, float(rng.uniform(4, 7)), uv_scale=0.2), w))
                if rng.random() < 0.5:                                      # loose rocks on the shelf
                    q = T(o * float(rng.uniform(3.0, 6.5)), 0.1, float(rng.uniform(-2, 2)), m)
                    r = float(rng.uniform(0.3, 0.9))
                    self.add("stone", M.transform(M.sphere(1.0, 8, 5), glm.scale(q, glm.vec3(r * 1.3, r * 0.7, r))))
                if rng.random() < 0.18:                                     # mountains behind
                    q = glm.vec3(m * glm.vec4(o * float(rng.uniform(22, 50)), 0, 0, 1))
                    hgt = float(rng.uniform(45, 95))
                    self.add("stone", M.transform(M.cone(float(rng.uniform(14, 30)), hgt, 7, uv_repeat=(6, 5)),
                                                  glm.rotate(T(q.x, p.y - 60 + hgt * 0.15, q.z), float(rng.uniform(0, 6)), UP)))
                s += 4.0

    def _build_bridges(self):
        """Stone bridges over the gorge: a deck, broken parapets, tall pillars going
        down into the fog, and an ARCH between each pair of pillars."""
        tr, rng = self.track, self.rng
        for s0, s1 in tr.ranges("B"):
            s = s0 - 4.0
            while s < s1 + 4.0:
                m = self.frame(s)
                deck = M.transform(M.box(5.4, 1.0, 4.05, uv_scale=0.4), T(0, -0.55, 0, m))
                walls = []
                for side in (-1, 1):
                    if rng.random() < 0.82:
                        h = float(rng.uniform(0.5, 1.0))
                        walls.append(M.transform(M.box(0.5, h, 4.0, uv_scale=0.5), T(side * 2.6, h / 2 - 0.05, 0, m)))
                if self._in_collapse(s):
                    self._add_falling(deck, s, "bricks")
                    for wgeo in walls:
                        self._add_falling(wgeo, s, "bricks")
                else:
                    self.add("bricks", deck)
                    for wgeo in walls:
                        self.add("bricks", wgeo)
                s += 4.0
            # pillars every 24 m, arches between them
            n = int((s1 - s0) // 24)
            for k in range(n + 1):
                sp = s0 + k * (s1 - s0) / max(n, 1)
                m = self.frame(sp)
                top = tr.pos(sp).y
                h = top + 70.0
                pil = M.transform(M.box(3.6, h, 3.2, uv_scale=0.15), T(0, -1.0 - h / 2, 0, m))
                if self._in_collapse(sp):
                    self._add_falling(pil, sp, "bricks")
                else:
                    self.add("bricks", pil)
                if k < n:
                    sm = (sp + s0 + (k + 1) * (s1 - s0) / max(n, 1)) / 2
                    if self._in_collapse(sm):
                        continue
                    span = (s1 - s0) / max(n, 1) - 3.6
                    mm = self.frame(sm)
                    r = span / 2
                    for j in range(15):
                        a = math.pi * j / 14
                        blk = glm.rotate(T(0, -1.2 - r + math.sin(a) * r, -math.cos(a) * r, mm), a - math.pi / 2, X)
                        self.add("bricks", M.transform(M.box(4.6, 1.3, 2.2, uv_scale=0.4), blk))

    def _build_stations(self):
        """A wooden platform with a lamp at the start; at the end, a platform, a lamp,
        and a buffer stop that the trailer will crash into."""
        tr = self.track
        for s, end in ((4.0, False), (tr.length - 3.0, True)):
            m = self.frame(s)
            o = self.outward(s)
            for k in range(-3, 4):
                self.add("old_wood", M.transform(M.box(3.0, 0.9, 1.9, uv_scale=0.6), T(o * 3.4, 0.2, k * 2.0, m)))
            lamp = glm.vec3(m * glm.vec4(o * 4.4, 3.2, 0.5, 1))
            base = glm.vec3(m * glm.vec4(o * 4.6, 0.6, 0.5, 1))
            self.add("iron", M.segment(base, lamp + glm.vec3(0, 0.3, 0), 0.07, 0.05, 8))
            self.add("lamp_glass", M.transform(M.box(0.3, 0.45, 0.3), T(lamp.x, lamp.y, lamp.z)))
            self.point_lights.append(("lamp", lamp))
            if end:
                b = T(0, 0, 2.2, m)
                self.add("old_wood", M.transform(M.box(2.4, 0.45, 0.4), T(0, 0.75, 0, b)))
                for sx in (-0.8, 0.8):
                    self.add("old_wood", M.transform(M.box(0.3, 1.0, 0.3), T(sx, 0.5, 0.2, b)))
                    self.add("old_wood", M.segment(glm.vec3(b * glm.vec4(sx, 1.0, 0.1, 1)),
                                                   glm.vec3(b * glm.vec4(sx, 0.0, 1.6, 1)), 0.11, 0.11, 6))
                self.add("cloth_red", M.transform(M.box(2.0, 0.25, 0.42), T(0, 0.75, -0.05, b)))
        for piece in self.falling:                      # the collapsing pieces become meshes of their own
            piece["meshes"] = [(M.Mesh(M.merge(g)), mat) for mat, g in piece["geos"].items()]
            del piece["geos"]


# ======================================================================
class Dementor:
    """A tall faceless figure in a ragged cloak, floating.  A deep hood with only
    darkness inside, thin bony arms, and a long robe that ripples as if under water."""
    ARC = [(math.sin(a) * 0.4, 0.0, -math.cos(a) * 0.32) for a in np.linspace(-2.9, 2.9, 10)]

    def __init__(self, pos, rng, height=3.2, drifter=False, floating=True):
        self.home = glm.vec3(pos)
        self.pos = glm.vec3(pos)
        self.yaw = float(rng.uniform(0, 6.28))
        self.h = height
        self.phase = float(rng.uniform(0, 100))
        self.drifter = drifter
        self.floating = floating
        self.cloth = None
        self.cloth_time = None
        self.fade = 1.0
        self.raise_arms = 0.0
        arc = np.array(self.ARC)
        self.robe_width = float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())

    def body(self, t):
        bob = 0.25 * math.sin(t * 0.6 + self.phase)
        root = glm.rotate(T(self.pos.x, self.pos.y + bob, self.pos.z), self.yaw, UP)
        return glm.rotate(root, 0.12 + 0.05 * math.sin(t * 0.4 + self.phase), X)     # bent forward

    def update(self, dt, t, target, track_point):
        to = target - self.pos
        d = glm.length(glm.vec3(to.x, 0, to.z))
        if d < 70:                                                    # it turns to watch you pass
            want = math.atan2(to.x, to.z)
            diff = (want - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw += diff * min(1.0, dt * 0.8)
        if self.drifter and d < 40 and track_point is not None:      # some drift towards the rails
            goal = track_point + glm.normalize(self.home - track_point) * 3.5
            goal.y = self.home.y
            self.pos += (goal - self.pos) * min(1.0, dt * 0.25)
        return d

    def update_cloth(self, t, active):
        if not active:
            self.cloth = None
            return
        sh = self.h
        bm = np.array(T(0, sh * 0.78, 0, self.body(t)), dtype=np.float64)
        anchors = (np.array([[*p, 1.0] for p in self.ARC]) @ bm.T)[:, :3]
        if self.cloth is None:
            self.cloth = Cloth(cols=10, rows=12, length=sh * 0.85, width_top=self.robe_width, flare=1.8,
                               rng=np.random.default_rng(int(self.phase * 10)), tatter=0.5, stiffness=3, drag=0.5)
            self.cloth_time = t
        dt = min(max(t - self.cloth_time, 1e-3), 0.05)
        self.cloth_time = t
        # "under water": a slow swirling current with an upward lift
        wind = (0.7 * math.sin(t * 0.5 + self.phase), 2.6, 0.7 * math.cos(t * 0.37 + self.phase))
        no_ground = lambda x, z: np.full_like(np.asarray(x, float), -1e4)
        ell = lambda y: (np.where((y > -sh) & (y < 0.1), 0.24, 0.0), np.where((y > -sh) & (y < 0.1), 0.2, 0.0))
        self.cloth.step(dt, anchors, wind, np.linalg.inv(bm), bm, ell, no_ground)

    def parts(self, t, alpha):
        out = []
        robe = (0.035, 0.035, 0.042)
        bone = (0.33, 0.33, 0.3)
        a = alpha * self.fade
        b = self.body(t)
        sh = self.h * 0.78                                            # shoulder height
        if self.cloth is not None and self.cloth.pos is not None:
            out.append(Part(self.cloth.upload(), IDENTITY, "wool", robe, alpha=a))
        else:                                                         # far away: a simple cone robe
            sway = math.sin(t * 0.7 + self.phase) * 0.08
            out.append(Part("cloak", glm.scale(glm.rotate(T(0, sh - self.h * 0.95, 0, b), sway, Z),
                                                glm.vec3(1.5, self.h * 0.95, 1.3)), "wool", robe, alpha=a))
        out.append(Part("sphere", glm.scale(T(0, sh, 0, b), glm.vec3(0.95, 0.3, 0.6)), "wool", robe, alpha=a))
        hood = glm.rotate(T(0, sh + 0.32, 0.12, b), 0.35 + 0.1 * math.sin(t * 0.5 + self.phase), X)
        out.append(Part("sphere", glm.scale(hood, glm.vec3(0.62, 0.78, 0.7)), "wool", robe, alpha=a))
        out.append(Part("cone", glm.scale(glm.rotate(T(0, 0.15, -0.18, hood), -0.9, X), glm.vec3(0.55, 0.6, 0.55)),
                        "wool", robe, alpha=a))
        out.append(Part("sphere", glm.scale(T(0, -0.05, 0.26, hood), glm.vec3(0.4, 0.52, 0.2)), "white",
                        (0, 0, 0), alpha=a))                         # the empty, black opening
        for side in (1, -1):                                          # long thin arms, bony hands
            up = self.raise_arms
            s1 = glm.rotate(T(0.4 * side, sh - 0.05, 0.05, b), -0.25 - 2.0 * up + 0.12 * math.sin(t * 0.8 + side), X)
            s1 = glm.rotate(s1, (0.15 + 0.35 * up) * side, Z)
            out.append(Part("cap_sleeve2", glm.scale(s1, glm.vec3(1.1, 1.9, 1.1)), "wool", robe, alpha=a))
            el = glm.rotate(T(0, -0.7, 0, s1), -0.3 - 0.2 * math.sin(t * 0.6 + side), X)
            out.append(Part("cyl", glm.scale(T(0, -0.55, 0, el), glm.vec3(0.05, 0.55, 0.05)), "stone", bone, alpha=a))
            hand = T(0, -0.58, 0, el)
            for k in range(3):
                f = glm.rotate(glm.rotate(T((k - 1) * 0.03, 0, 0, hand), (k - 1) * 0.18, Z), 0.25, X)
                out.append(Part("cyl", glm.scale(T(0, -0.26, 0, f), glm.vec3(0.012, 0.26, 0.012)), "stone", bone, alpha=a))
        return out


# ======================================================================
class Ride:
    BASE_SPEED = 7.5
    BURST_SPEED = 14.0

    def __init__(self, game):
        self.game = game
        self.world = game.world
        tr = self.world.track
        self.track = tr
        self.s = 4.0
        self.speed = 0.0
        self.start_delay = 2.5                       # a moment on the platform before the jolt
        self.time = 0.0
        self.narr_i = 0
        self.next_clack = 11.0
        self.pending = []                            # [(time, sound, volume)]
        self.creak_timer = 3.0
        self.crashed = None
        self.prev_yaw = tr.yaw(self.s)
        self.bank = 0.0
        self.wheel = 0.0
        self.torch = glm.vec3(0)
        self.torch_power = 1.0
        b1, b2 = tr.ranges("B")
        self.reveal = (b1[0] + 15, b1[0] + 75, b1[1] - 25)          # fog thins, holds, closes again
        self.dragon_s = b1[1] + 70
        self.dragon_done = False
        self.burst = (self.world.collapse[0] - 10, self.world.collapse[1] + 25)
        self.spirit_s = tr.ranges("L")[1][1] - 40                   # on the rails, near the end of the west ledge
        self.collapse_warned = False
        rng = np.random.default_rng(9)
        self.dementors = []
        s = b1[0] - 30
        while s < b2[1]:
            p = tr.pos(s)
            m = self.world.frame(s)
            o = self.world.outward(s)
            bridge = tr.kind[tr.i(s)] == "B"
            if bridge:
                side = 1.0 if rng.random() < 0.5 else -1.0
                q = glm.vec3(m * glm.vec4(side * float(rng.uniform(6, 14)), float(rng.uniform(0.0, 4.0)), 0, 1))
            elif rng.random() < 0.65:                                     # over the drop, on the gorge side
                q = glm.vec3(m * glm.vec4(-o * float(rng.uniform(5, 12)), float(rng.uniform(0.0, 3.0)), 0, 1))
            else:                                                         # standing on the rocks above
                q = glm.vec3(m * glm.vec4(o * float(rng.uniform(8, 10)), float(rng.uniform(5, 9)), 0, 1))
            if abs(s - self.spirit_s) > 30:
                self.dementors.append(Dementor(q, rng, float(rng.uniform(2.9, 3.6)), drifter=rng.random() < 0.3))
            s += float(rng.uniform(15, 28))
        sp = tr.pos(self.spirit_s)
        self.spirit = Dementor(sp + glm.vec3(0, 0.6, 0), rng, 3.8)
        self.spirit.yaw = tr.yaw(self.spirit_s) + math.pi                # facing the trailer
        self.spirit_hit = False
        self.dementors.append(self.spirit)
        game.camera.yaw = tr.yaw(self.s)
        game.camera.pitch = -0.05
        game.camera.distance = game.camera.current = 4.6
        game.fog_mult = 1.0
        game.frost = 0.0

    # ------------------------------------------------------------------
    def trailer_matrix(self):
        tr = self.track
        p = tr.pos(self.s)
        f = tr.fwd(self.s)
        pitch = math.asin(max(-1.0, min(1.0, f.y)))
        m = glm.rotate(T(p.x, p.y + 0.2, p.z), tr.yaw(self.s), UP)
        m = glm.rotate(m, -pitch, X)
        jolt = 0.012 * math.sin(self.time * 23) * min(1.0, self.speed / 6)          # rail joints
        return glm.rotate(T(0, jolt, 0, m), self.bank, Z)

    def update(self, dt):
        g, tr = self.game, self.track
        self.time += dt
        # ---- speed along the track ------------------------------------------
        if self.crashed is not None:
            self.crashed += dt
            g.camera.shake = max(0.0, 2.2 - self.crashed * 1.5)
            if self.crashed > 3.2:
                g.finish_ride()             # loads the next chapter...
                return                      # ...so nothing of the ride may run after this
            target = 0.0
        elif self.start_delay > 0:
            self.start_delay -= dt
            target = 0.0
            if self.start_delay <= 0:
                g.sound("gate", 0.5)
                g.camera.shake = 0.8
        else:
            target = self.BASE_SPEED
            k = abs(float(tr.curv[tr.i(self.s)]))
            target = min(target, math.sqrt(3.5 / max(k, 1e-4)))           # slow down in sharp curves
            if self.burst[0] < self.s < self.burst[1]:
                target = self.BURST_SPEED
            if self.s > tr.length - 60:
                target = 6.5                                              # too fast to stop...
        acc = 2.2 if target > self.speed else 3.5
        self.speed += max(-acc * dt, min(acc * dt, target - self.speed))
        if self.crashed is None:
            self.s += self.speed * dt
            if self.s >= tr.length - 3.4:                                 # the buffer stop
                self.s = tr.length - 3.4
                self.crashed = 0.0
                self.speed = 0.0
                g.sound("hit", 1.0)
                g.sound("gate", 0.9)
                g.hit_flash = 1.0
                g.fade_target = 1.0
        self.wheel += self.speed * dt / 0.38
        k = float(tr.curv[tr.i(self.s)])
        self.bank += (max(-0.2, min(0.2, -k * self.speed ** 2 * 0.06)) - self.bank) * min(1.0, dt * 3)

        # ---- the player rides on the trailer (HIERARCHY: trailer x offset) ----
        m = self.trailer_matrix()
        p = g.player
        yaw = tr.yaw(self.s)
        g.camera.yaw += yaw - self.prev_yaw                              # the view turns with the trailer
        self.prev_yaw = yaw
        vel = tr.fwd(self.s) * self.speed
        p.air = (-vel.x * 0.9, 0.0, -vel.z * 0.9)                        # the cape streams back in the wind
        if not g.selftest:
            g.camera.mouse(g.mouse_dx, g.mouse_dy)
        g.mouse_dx = g.mouse_dy = 0.0
        p.update(dt, 0, 0, False, g.camera.yaw, g.camera.pitch, self.world)
        p.pos = glm.vec3(m * glm.vec4(0.25, 0.62, -0.6, 1))
        self.world.deck_y = p.pos.y
        g.camera.update(dt, p, self.world)
        p.parts()
        burst = 1.0 if self.burst[0] < self.s < self.burst[1] else 0.0
        g.camera.fov += ((60 + 10 * burst) - g.camera.fov) * min(1.0, dt * 2)

        # ---- the torch on the trailer ----------------------------------------
        self.torch = glm.vec3(m * glm.vec4(-0.95, 2.62, 1.85, 1))
        rng = g.rng
        n = int(dt * 70 * self.torch_power + rng.random())
        if n:
            g.particles.emit(self.torch, n, (0.06, 0.03, 0.06), vel * 0.75 + glm.vec3(0, 1.3, 0), (0.25, 0.4, 0.25),
                             (1.0, 0.55 + 0.25 * rng.random(), 0.15, 0.95), 0.4, 0.13 * (0.5 + 0.5 * self.torch_power))
        if rng.random() < dt * 6:
            g.particles.emit(self.torch, 1, (0.05, 0.05, 0.05), vel * 0.6 + glm.vec3(0, 2.0, 0), (0.6, 0.6, 0.6),
                             (1.0, 0.6, 0.2, 1.0), 1.5, 0.025)
        if rng.random() < dt * 4:
            g.particles.emit(self.torch + glm.vec3(0, 0.4, 0), 1, (0.05, 0.05, 0.05), vel * 0.5 + glm.vec3(0, 0.8, 0),
                             (0.2, 0.2, 0.2), (0.12, 0.12, 0.12, 0.12), 1.2, 0.2, additive=False)
        lights = [l for l in self.world.point_lights if l[0] != "torch"]
        lights.append(("torch", self.torch))
        self.world.point_lights = lights

        # ---- dementors ---------------------------------------------------------
        near = []
        closest = 99.0
        i0, i1 = tr.i(self.s - 40), tr.i(self.s + 60)
        seg = tr.p[i0:i1 + 1:8]                                  # track points around the trailer
        for d in self.dementors:
            tp = None
            if d.drifter:
                k = int(np.argmin(((seg - np.array(d.home)) ** 2).sum(axis=1)))
                tp = glm.vec3(*seg[k])
            dist = d.update(dt, self.time, p.pos, tp)
            if dist < 45 and d.fade > 0.05:
                near.append((dist, d))
            if d is not self.spirit:
                closest = min(closest, dist)
        near.sort(key=lambda x: x[0])
        active = {id(d) for dist, d in near[:2] if dist < 30}          # cloth only for the 2 nearest
        for d in self.dementors:
            d.update_cloth(self.time, id(d) in active)
        g.danger = max(0.0, 1.0 - closest / 13.0) * 0.8
        self.torch_power += ((0.35 if closest < 10 else 1.0) - self.torch_power) * min(1.0, dt * 2)
        frost = max(0.0, 1.0 - closest / 9.0) * 0.5

        # ---- the spirit on the rails -------------------------------------------
        sp = self.spirit
        ahead = self.spirit_s - self.s
        if 0 < ahead < 30:
            sp.raise_arms += (1.0 - sp.raise_arms) * min(1.0, dt * 1.2)
        if not self.spirit_hit and ahead < 1.5:
            self.spirit_hit = True
            g.hit_flash = 1.0
            g.camera.shake = 1.6
            g.sound("scream", 0.9)
            g.sound("whisper", 1.0)
            g.say("It passes THROUGH you. Something cold stays behind.", 3.5)
        if self.spirit_hit:
            sp.fade = max(0.0, sp.fade - dt * 1.2)
            frost = max(frost, 0.9 * max(0.0, 1.0 - (self.s - self.spirit_s) / 25.0))
        g.frost += (frost - g.frost) * min(1.0, dt * 3)

        # ---- the castle appears through the fog ---------------------------------
        r0, r1, r2 = self.reveal
        if self.s < r1:
            clear = smooth((self.s - r0) / (r1 - r0))
        else:
            clear = 1.0 - smooth((self.s - r1) / (r2 - r1))
        g.fog_mult = 1.0 - 0.72 * clear

        # ---- the dragon --------------------------------------------------------
        if not self.dragon_done and self.s > self.dragon_s:
            self.dragon_done = True
            ahead_pt = tr.pos(self.s + self.speed * 2.3)
            g.scares.start_swoop(target=ahead_pt, fwd=tr.fwd(self.s))
        g.scares._update_swoop(dt)
        g.blobs = self.dragon_blobs()

        # ---- the bridge collapses behind you -----------------------------------
        if not self.collapse_warned and self.s > self.world.collapse[0] - 15:
            self.collapse_warned = True
            g.say("The bridge is breaking!", 3.0)
            g.sound("gate", 0.8)
        for piece in self.world.falling:
            if piece["t"] < 0 and self.s > piece["s"] + 6.0:
                piece["t"] = -piece["delay"] - 0.01
                piece["started"] = True
                g.sound("hit", 0.5, piece["centre"])
                g.camera.shake = max(g.camera.shake, 0.7)
            if piece.get("started"):
                piece["t"] += dt
        if self.burst[0] < self.s < self.burst[1]:
            g.camera.shake = max(g.camera.shake, 0.35)
            for _ in range(int(dt * 40)):                                # wind streaks rushing past
                q = g.camera.position + g.camera.front * float(rng.uniform(2, 9)) + glm.vec3(*rng.uniform(-3, 3, 3))
                g.particles.emit(q, 1, (0, 0, 0), -vel * 1.5, (0.3, 0.3, 0.3), (0.7, 0.75, 0.8, 0.25), 0.4, 0.03,
                                 additive=False)

        # ---- sound: the wheels over rail joints, the old wood creaking ----------
        if self.s > self.next_clack:
            self.next_clack += 11.0
            g.sound("clack", 0.55)
            self.pending.append((self.time + 3.0 / max(self.speed, 1.0), "clack", 0.45))
        self.creak_timer -= dt
        if self.creak_timer <= 0 and self.speed > 1:
            self.creak_timer = float(rng.uniform(4, 9))
            g.sound("creak", 0.35)
        for item in list(self.pending):
            if self.time >= item[0]:
                self.pending.remove(item)
                g.sound(item[1], item[2])

        # ---- narration (placeholder text: the story comes later) ----------------
        if self.narr_i < len(NARRATION) and self.s > NARRATION[self.narr_i][0]:
            g.caption = [NARRATION[self.narr_i][1], 7.0]
            g.sound("whisper", 0.5)
            self.narr_i += 1
        g.particles.update(dt, g.time, p.pos, self.world)

    # ------------------------------------------------------------------
    def dragon_blobs(self):
        """Spheres that stand in for the flying dragon in the BLOB SHADOW (lighting.glsl)."""
        d = self.game.scares.swoop
        if d is None:
            return []
        f = glm.vec3(math.sin(d.heading), 0, math.cos(d.heading))
        r = glm.vec3(f.z, 0, -f.x)
        s = d.scale
        return [(d.pos + f * 1.5 * s, 3.2 * s), (d.pos - f * 4 * s, 2.2 * s),
                (d.pos + r * 6 * s, 3.0 * s), (d.pos - r * 6 * s, 3.0 * s),
                (d.pos + r * 12 * s - f * 1.5 * s, 2.4 * s), (d.pos - r * 12 * s - f * 1.5 * s, 2.4 * s)]

    def build_trailer(self):
        """The trailer is built ONCE into a few merged meshes in its own (local) space:
        drawing it is then a handful of draw calls with the trailer's matrix."""
        box = lambda m, sx, sy, sz: M.transform(M.box(sx, sy, sz, uv_scale=0.6), glm.scale(m, glm.vec3(sx, sy, sz) * 0 + 1))
        B = lambda x, y, z, sx, sy, sz, rot=0.0: M.transform(M.box(sx, sy, sz, uv_scale=0.6), glm.rotate(T(x, y, z), rot, UP))
        C = lambda x, y, z, r, h: M.transform(M.cylinder(r, r, h, 12), T(x, y, z))
        wood = [B(0, 0.7, 0, 2.2, 0.08, 4.1), B(0, 0.98, 2.03, 2.2, 0.5, 0.08),
                B(0.55, 1.1, 1.0, 0.75, 0.75, 0.75, 0.25)]
        dark = [B(0, 0.55, 0, 2.0, 0.22, 3.8), B(0.6, 1.62, 1.05, 0.45, 0.4, 0.45, -0.4), C(-0.55, 0.74, -1.35, 0.31, 0.85)]
        iron = [C(-0.95, 0.74, 1.85, 0.04, 1.75), C(-0.95, 2.42, 1.85, 0.18, 0.16)]
        for sx in (-1, 1):
            wood.append(B(sx * 1.07, 0.98, 0, 0.08, 0.5, 4.1))
            for sz in (-1, 1):
                iron.append(B(sx * 1.07, 0.95, sz * 2.02, 0.12, 0.66, 0.12))
            iron.append(M.transform(M.cylinder(0.05, 0.05, 1.8, 6), glm.rotate(T(sx * 0.9, 0.38, 0), 0.0, UP) *
                                    glm.rotate(IDENTITY, math.pi / 2, Z) * glm.translate(IDENTITY, glm.vec3(0, -0.9, 0))))
        self.trailer_meshes = [(M.Mesh(M.merge(wood)), (0.62, 0.55, 0.47)), (M.Mesh(M.merge(dark)), (0.35, 0.3, 0.26)),
                               (M.Mesh(M.merge(iron)), (0.28, 0.27, 0.29))]
        # one wheel: iron rim + two crossed wooden spokes, along local y (turned to the axle below)
        wheel = [M.transform(M.cylinder(0.38, 0.38, 0.12, 14), T(0, -0.06, 0)),
                 M.transform(M.box(0.7, 0.13, 0.06), IDENTITY), M.transform(M.box(0.06, 0.13, 0.7), IDENTITY)]
        self.wheel_mesh = M.Mesh(M.merge(wheel))

    def trailer_parts(self):
        if not hasattr(self, "trailer_meshes"):
            self.build_trailer()
        m = self.trailer_matrix()
        tex = {0: "old_wood", 1: "old_wood", 2: "metal"}
        out = [Part(mesh, m, tex[k], tint) for k, (mesh, tint) in enumerate(self.trailer_meshes)]
        for sx in (-1, 1):
            for sz in (-1, 1):
                w = glm.rotate(glm.rotate(T(sx * 0.82, 0.38, sz * 1.25, m), math.pi / 2, Z), self.wheel, Y)
                out.append(Part(self.wheel_mesh, w, "metal", (0.3, 0.28, 0.27)))
        k = self.torch_power
        out.append(Part("sphere", glm.scale(T(-0.95, 2.66, 1.85, m), glm.vec3(0.22, 0.34, 0.22) * (0.6 + 0.4 * k)),
                        "white", (0, 0, 0), (2.8 * k, 1.5 * k, 0.4 * k)))
        return out

    def falling_matrix(self, piece):
        t = max(0.0, piece["t"])
        c = piece["centre"]
        drop = 0.5 * 9.8 * t * t
        rot = glm.rotate(IDENTITY, t * t * 0.35, piece["spin"])
        return glm.translate(IDENTITY, glm.vec3(0, -drop, 0)) * glm.translate(IDENTITY, c) * rot * glm.translate(IDENTITY, -c)

    def visible_falling(self):
        return [(p, self.falling_matrix(p)) for p in self.world.falling if p["t"] < 7.0]

    def draw_solid(self):
        g = self.game
        g.draw_parts(self.trailer_parts())
        for piece, m in self.visible_falling():
            for mesh, mat in piece["meshes"]:
                tex, tint, spec, shine, _ = self.world.MATERIALS[mat]
                g.draw(mesh, m, tex, tint, spec=spec, shininess=shine)

    def draw_blended(self):
        g = self.game
        g.scene.set_vec3("rimColor", (0.08, 0.12, 0.2))
        for d in self.dementors:
            if d.fade > 0.02 and glm.length(d.pos - g.camera.position) < 80 and g.in_view(d.pos, 5.0):
                g.draw_parts(d.parts(self.time, 0.94))
        g.scene.set_vec3("rimColor", (0, 0, 0))

    def shadow_casters(self, lp, far):
        out = []
        for pt in self.trailer_parts():
            if pt.emission == (0, 0, 0):
                mesh = self.game.meshes[pt.mesh] if isinstance(pt.mesh, str) else pt.mesh
                out.append((mesh, pt.matrix, pt.texture, 0.0, 0.0, (1, 1), glm.vec3(pt.matrix[3]), 3.0))
        for piece, m in self.visible_falling():
            c = glm.vec3(m * glm.vec4(piece["centre"], 1))
            if glm.length(c - lp) < far + 8:
                for mesh, mat in piece["meshes"]:
                    out.append((mesh, m, mat, 0.0, 0.0, (1, 1), c, 8.0))
        return out
