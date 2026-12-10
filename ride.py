"""ride.py - THE CROSSING: the trailer ride between Chapter I and Chapter II.

A short FILM you sit inside: the wraith rides an old mine cart down a mountain
line, along cliff ledges and over two bridges with sharp, fast turns, through
thick fog.  Black cinema bars frame the screen, the spirit's words appear as
subtitles in them, and at key moments the camera turns by itself to SHOW you
something (a castle in the fog, a white lady on the bridge, the bridge falling
behind you).  You can still look around with the mouse.

Graphics ideas used here:
  * the TRACK is a Catmull-Rom spline resampled by ARC LENGTH (true speed in m/s);
    the cart's matrix comes from the tangent (yaw, pitch) and the curvature (lean)
  * the cart's MOTION is a set of damped SPRINGS: it leans into curves and swings
    back, gets small vertical kicks at the rail joints and sideways knocks in sharp
    curves - realistic jolts, never a random camera shake
  * HIERARCHY: the player stands IN the cart: player = cart matrix x offset;
    the camera ROLLS with the cart (camera.py)
  * falling bridge pieces: translation x rotation around their own centre
  * the dragon's shadow: an ANALYTIC "BLOB" SHADOW in the fragment shader
  * imported models (models.py): the cart, cliffs, lamp posts, towers, a far
    castle, and the ghosts made in Blender (tools/blender/ghosts.py)
"""
import math

import glm
import numpy as np

import meshes as M
import models
from characters import Part, Dragon, Wraith
from world import World, T, UP

IDENTITY = glm.mat4(1.0)
X, Y, Z = glm.vec3(1, 0, 0), glm.vec3(0, 1, 0), glm.vec3(0, 0, 1)

# (x, y, z, kind)  kind: L = ledge on the mountainside, B = bridge over the gorge
# Sharp turns on purpose: an S-curve on the first bridge, a HAIRPIN around a rock
# spur, and a zig-zag over the second bridge (the one that collapses).
CONTROL = [
    (110, 0.0, -170, "L"), (110, 0.0, -140, "L"), (111, -0.5, -100, "L"), (106, -1.5, -62, "L"),
    (96, -2.5, -32, "B"), (70, -4.0, -12, "B"), (44, -4.5, -24, "B"), (18, -3.5, -8, "B"),
    (-6, -2.5, 18, "L"), (-24, -2.0, 36, "L"), (-44, -1.5, 52, "L"), (-58, -1.0, 74, "L"),
    (-48, -0.5, 94, "L"), (-24, 0.0, 98, "L"), (2, 0.5, 106, "B"), (22, 0.0, 128, "B"),
    (6, -1.0, 150, "B"), (-12, -1.5, 168, "B"), (6, -1.0, 190, "B"), (30, 0.0, 202, "L"),
    (58, 0.5, 210, "L"), (80, 1.0, 214, "L"),
]

# what the spirit says during the ride: (distance in metres along the track, text)
# PLACEHOLDER lines - the real story is written at the end of the project
NARRATION = [   # the greater spirit tells its story (old English: it is very old)
    (14, "The flames thou bearest are warm with my memory... Canst thou hear me, little lantern?"),
    (90, "Hearken, then. This line once bore the living up unto the castle of Blackmere."),
    (165, "There, in the mist - the old keep. A lord dwelt there who would not die."),
    (265, "He chained me, the spirit of this wood, and fed upon the souls of all who perished here."),
    (345, "Dost thou see her? 'Tis Wren, his daughter. She waited for him, every night. Look not into her eyes."),
    (440, "This bridge remembereth every weight it bore. It shall not hold thine for long."),
    (560, "We draw near. Soon shalt thou answer me, and I shall hear thee."),
]


def fire(ps, rng, tip, vel, dt, power=1.0):
    """A torch FLAME made of particles in LAYERS, like a real one:
         core  - small, hot yellow, short-lived, right at the wick
         body  - amber, rises and shrinks
         tips  - deep red-orange tongues that break off and flicker away
         smoke - a thin dark trail above; and now and then a spark
    The wind of the ride (vel) bends it all backwards."""
    wind = vel * 0.55
    n = int(dt * 55 * power + rng.random())
    if n:
        ps.emit(tip, n, (0.03, 0.015, 0.03), wind * 0.3 + glm.vec3(0, 0.6, 0), (0.08, 0.15, 0.08),
                (1.0, 0.62, 0.2, 0.45), 0.2, 0.06 * (0.6 + 0.4 * power))                        # core
    n = int(dt * 70 * power + rng.random())
    if n:
        ps.emit(tip + glm.vec3(0, 0.05, 0), n, (0.05, 0.03, 0.05), wind * 0.7 + glm.vec3(0, 1.1, 0), (0.18, 0.3, 0.18),
                (1.0, 0.42 + 0.1 * rng.random(), 0.07, 0.38), 0.36, 0.1 * (0.6 + 0.4 * power))     # body
    if rng.random() < dt * 30 * power:
        ps.emit(tip + glm.vec3(0, 0.14, 0), 1, (0.05, 0.03, 0.05), wind + glm.vec3(0, 1.6, 0), (0.3, 0.3, 0.3),
                (0.95, 0.28, 0.05, 0.45), 0.3, 0.07)                                             # tips
    if rng.random() < dt * 9:
        ps.emit(tip + glm.vec3(0, 0.35, 0), 1, (0.05, 0.05, 0.05), wind * 0.9 + glm.vec3(0, 0.9, 0), (0.2, 0.2, 0.2),
                (0.16, 0.14, 0.13, 0.3), 1.4, 0.18, additive=False)                              # smoke
    if rng.random() < dt * 3:
        ps.emit(tip, 1, (0.04, 0.04, 0.04), wind * 0.6 + glm.vec3(0, 2.2, 0), (0.7, 0.6, 0.7),
                (1.0, 0.6, 0.2, 1.0), 1.2, 0.02)                                                 # a spark


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ======================================================================
TORCH_X = 0.64          # the torch poles: just outside the cart's side walls (half-width 0.607)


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
        self._build_set_pieces()
        self._clear_the_line()
        self._build_backdrop()
        # (no ring of far mountains any more - Miro, 9 Dec: floating islands in the fog instead)
        self._build_islands()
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
        """+1 or -1: which local x side is the MOUNTAIN.  On a ledge the rock wall is on the
        inside of the bend (the track is cut into the mountainside); on straight parts
        it is the side away from the middle of the gorge (x = 0)."""
        tr = self.track
        k = float(np.mean(tr.curv[tr.i(s - 6):tr.i(s + 6) + 1]))
        if abs(k) > 0.004:
            return -1.0 if k > 0 else 1.0
        p = tr.pos(s)
        left = glm.vec3(math.cos(tr.yaw(s)), 0, -math.sin(tr.yaw(s)))            # local +x
        return 1.0 if glm.dot(glm.vec3(p.x, 0, p.z), left) > 0 else -1.0

    def prop(self, name, pos, yaw, scale, tint=(1, 1, 1), fog_scale=1.0, height=None):
        """Place an imported model (models.py) at pos; height: wanted height in metres.
        The old low-poly rock ('cliff_game') is replaced by the photo-scanned rock SPIRE
        (Sketchfab "Peak, cliff, mountain, rock"), filled into a solid mountain in Blender
        (tools/blender/fill_mountain.py: the scan was one-sided, "a curtain" - Miro, 9 Dec)."""
        if name == "cliff_game":
            old = models.get("cliff_game", self.tex["white"])
            height = old.size.y * scale
            name, tint = "mtn_peak_full", (0.62, 0.62, 0.66)
        model = models.get(name, self.tex["white"])
        if height is not None:
            scale = height / max(model.size.y, 1e-6)
        m = glm.scale(glm.rotate(T(pos.x, pos.y, pos.z), yaw, UP), glm.vec3(scale))
        prop = models.Prop(model, m, scale, tint, fog_scale, pos=glm.vec3(pos), yaw=yaw)
        prop.cast_shadow = name != "mtn_peak_full"                     # the spires stand far from the lantern
        self.props.append(prop)
        return model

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

    def boulder(self):
        """ONE small rock made from the cliff rock model (assets/cliff_game, 7000 triangles):
        its vertices snapped to a coarse grid and merged (VERTEX CLUSTERING) leave a few
        hundred triangles; every face gets its own flat normal, so the rock looks chipped
        and angular.  Scaled to about 1 m high, its base at y = 0."""
        if getattr(self, "_boulder", None) is None:
            geo = models.get("cliff_game", self.tex["white"]).geometry
            v, i = geo[0] if len(geo) == 1 else M.merge(geo)
            pos = v[:, :3].astype(np.float64)
            size = pos.max(axis=0) - pos.min(axis=0)
            cell = size.max() / 9.0
            keys = np.round(pos / cell).astype(np.int64)
            _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            inv = inv.ravel()
            snapped = np.zeros((len(first), 3))
            np.add.at(snapped, inv, pos)
            snapped /= np.bincount(inv)[:, None]
            tri = self._faces(inv, i)
            p3 = snapped[tri].reshape(-1, 3)
            p3 -= [ (p3[:, 0].min() + p3[:, 0].max()) / 2, p3[:, 1].min(), (p3[:, 2].min() + p3[:, 2].max()) / 2]
            p3 /= p3[:, 1].max()
            a, b, c = p3[0::3], p3[1::3], p3[2::3]
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            n = np.repeat(n, 3, axis=0)
            uv = np.stack([p3[:, 0] + p3[:, 2] * 0.5, p3[:, 1] + p3[:, 2] * 0.5], axis=1) * 0.6
            vv = np.hstack([p3, n, uv]).astype(np.float32)
            self._boulder = (vv, np.arange(len(vv), dtype=np.uint32))
        return self._boulder

    @staticmethod
    def _faces(inv, i):
        """The triangles left after vertex clustering: no collapsed ones, no duplicates."""
        tri = inv[np.asarray(i).reshape(-1, 3)]
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
        _, keep = np.unique(np.sort(tri, axis=1), axis=0, return_index=True)
        return tri[np.sort(keep)]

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
                if rng.random() < 0.5:                                      # loose rocks on the shelf
                    # a real ROCK (the cliff model, simplified and faceted), not a round ball (Miro, 10 Dec)
                    r = float(rng.uniform(0.35, 1.0))
                    q = glm.rotate(T(o * float(rng.uniform(3.0, 6.5)), -0.12 * r, float(rng.uniform(-2, 2)), m),
                                   float(rng.uniform(0, 6.28)), UP)
                    self.add("stone", M.transform(self.boulder(), glm.scale(q, glm.vec3(
                        r * float(rng.uniform(2.4, 3.4)), r * float(rng.uniform(0.6, 1.0)), r * float(rng.uniform(2.0, 2.9))))))
                s += 4.0
            # the cliff: big rock models (tools/blender/castle.py made them light) on the mountain side
            s = s0
            while s < s1:
                m = self.frame(s)
                o = self.outward(s)
                q = glm.vec3(m * glm.vec4(o * float(rng.uniform(13.0, 16.0)), -6.0, 0, 1))    # well clear of the line
                self.prop("cliff_game", q, float(rng.uniform(0, 6.28)), float(rng.uniform(0.45, 0.7)),
                          tint=(0.75, 0.75, 0.78))
                s += float(rng.uniform(14, 20))
            # old wooden lamp posts along the ledge, each with a warm light
            s = s0 + 10
            while s < s1 - 5:
                m = self.frame(s)
                o = self.outward(s)
                q = glm.vec3(m * glm.vec4(o * 3.1, 0.0, 0, 1))
                yaw = self.track.yaw(s) + (-math.pi / 2 if o > 0 else math.pi / 2)     # the lamp hangs over the line
                self.prop("lamp post", q, yaw, 1.0, height=3.4, tint=(0.8, 0.75, 0.7))
                self.point_lights.append(("lamp", glm.vec3(m * glm.vec4(o * 2.4, 3.05, 0, 1))))
                s += 38.0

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


    def _clear_the_line(self):
        """No rock may stand ON the line: any cliff whose footprint reaches the track is
        pushed straight away from it (so the cart never rides 'through a mountain')."""
        tr = self.track
        pts = np.array([[tr.pos(s).x, tr.pos(s).z] for s in np.arange(0, tr.length, 1.0)])
        for p in self.props:
            if p.model.name not in ("cliff_game", "mtn_peak_full", "gothic_tower_game"):
                continue
            r = max(p.model.size.x, p.model.size.z) * 0.5 * p.scale
            for _ in range(6):
                d = np.hypot(pts[:, 0] - p.centre.x, pts[:, 1] - p.centre.z)
                i = int(np.argmin(d))
                if d[i] >= r + 4.0:
                    break
                away = glm.vec3(p.centre.x - pts[i, 0], 0, p.centre.z - pts[i, 1])
                away = glm.normalize(away) if glm.length(away) > 1e-3 else glm.vec3(1, 0, 0)
                shift = away * (r + 4.0 - d[i] + 0.5)
                p.matrix = glm.translate(glm.mat4(1.0), shift) * p.matrix
                p.centre += shift

    def _build_islands(self):
        """FLOATING ISLANDS drifting in the fog around the line (Sketchfab: 'Floating Island'
        by zhuxiaolin - earth with roots hanging under it - and by LetsPrintio - a rock peak;
        reduced in Blender to assets/k_island_*): all sizes, near and far, high and low."""
        tr, rng = self.track, self.rng
        pts = np.array([[tr.pos(s).x, tr.pos(s).z] for s in np.arange(0, tr.length, 2.0)])
        self.islands = []
        n = 16
        for k in range(n):
            s_at = tr.length * (k + rng.uniform(0.2, 0.8)) / n
            m = self.frame(s_at)
            side = 1 if (k % 2 == 0) == (rng.random() < 0.8) else -1
            name = "k_island_roots" if k % 3 != 1 else "k_island_peak"
            h = float(rng.uniform(12, 24)) if name == "k_island_roots" else float(rng.uniform(24, 40))
            dist = float(rng.uniform(85, 210))
            # (seen from a little above or level: their tops show, not a dark belly overhead)
            q = glm.vec3(m * glm.vec4(side * dist, float(rng.uniform(-30, 2)) - h * 0.5, float(rng.uniform(-25, 25)), 1))
            model = models.get(name, self.tex["white"])
            r = max(model.size.x, model.size.z) * 0.5 * h / max(model.size.y, 1e-6)
            if np.min(np.hypot(pts[:, 0] - q.x, pts[:, 1] - q.z)) < r + 14.0:
                continue                                                  # (never over the line)
            self.prop(name, q, float(rng.uniform(0, 6.28)), 1.0, height=h, tint=(0.62, 0.6, 0.6),
                      fog_scale=0.45)
            self.props[-1].cast_shadow = False
            self.islands.append(self.props[-1])

    def _build_set_pieces(self):
        """Gothic towers on the rock spurs and the far castle in the fog (story)."""
        tr, rng = self.track, self.rng
        # a tower in the middle of the hairpin, and two standing on rocks in the gorge
        for s_at, side, dist, h in ((tr.length * 0.36, -1, 26, 26), (tr.length * 0.16, 1, 38, 22),
                                    (tr.length * 0.74, -1, 34, 30)):
            m = self.frame(s_at)
            rock = models.get("cliff_game", self.tex["white"])
            spire = models.get("mtn_peak_full", self.tex["white"])
            r = max(spire.size.x, spire.size.z) * 0.5 * rock.size.y / spire.size.y
            dist = max(dist, r + 8.0)                                            # the rock stays off the line
            q = glm.vec3(m * glm.vec4(side * self.outward(s_at) * dist, -14.0, 0, 1))
            # it stands on a FLOATING ISLAND (Sketchfab 'Floating Island Exp4', annaeregina69)
            self.prop("k_island_disc", glm.vec3(q.x, q.y + 12.4 - h * 0.9, q.z), float(rng.uniform(0, 6.28)), 1.0,
                      height=h * 0.9, tint=(0.55, 0.55, 0.58), fog_scale=0.6)
            self.prop("gothic_tower_game", glm.vec3(q.x, q.y + 12.0, q.z), float(rng.uniform(0, 6.28)), 1.0,
                      height=h, tint=(0.45, 0.45, 0.5), fog_scale=0.6)
        # the far castle: on a crag in the fog beside the first bridge
        b1 = tr.ranges("B")[0]
        m = self.frame((b1[0] + b1[1]) / 2)
        side = -self.outward((b1[0] + b1[1]) / 2)
        q = glm.vec3(m * glm.vec4(side * 150.0, 0, 40.0, 1))
        self.far_castle = glm.vec3(q.x, q.y + 40, q.z)
        # its crag: two huge cliff rocks, one on the other, the top one wide enough for the castle
        self.prop("cliff_game", glm.vec3(q.x, q.y - 95.0, q.z), 0.4, 2.6, tint=(0.5, 0.5, 0.54), fog_scale=0.28)
        self.prop("cliff_game", glm.vec3(q.x + 6, q.y - 40.0, q.z - 4), 2.2, 2.2, tint=(0.5, 0.5, 0.54), fog_scale=0.28)
        self.prop("fantastic_castle_game", glm.vec3(q.x, q.y + 46.0, q.z), float(rng.uniform(0, 6.28)), 1.0,
                  height=80.0, tint=(0.34, 0.34, 0.4), fog_scale=0.16)


# ======================================================================
class StoryGhost:
    """A ghost beside the line: the WHITE LADY (made in Blender, arms held out) or the
    GHOST DAUGHTER (Sketchfab).  Floats, bobs, fades in out of the fog as you come
    near, and turns slowly to watch you pass.  Drawn as a dark, see-through shade with a faint grey rim."""
    LADY = None

    def __init__(self, kind, pos, yaw, scale=1.0, drifter=False):
        self.kind, self.home, self.pos = kind, glm.vec3(pos), glm.vec3(pos)
        self.yaw, self.scale, self.drifter = yaw, scale, drifter
        self.phase = (pos.x * 0.37 + pos.z * 0.11) % 6.28
        self.fade = 0.0
        self.gone = False
        self.raise_arms = 0.0

    def update(self, dt, t, target, track_point):
        to = target - self.pos
        d = glm.length(glm.vec3(to.x, 0, to.z))
        if d < 60:
            want = math.atan2(to.x, to.z)
            diff = (want - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw += diff * min(1.0, dt * 0.7)
        if self.drifter and d < 35 and track_point is not None:          # it drifts towards the rails
            goal = track_point + glm.normalize(self.home - track_point) * 3.0
            goal.y = self.home.y
            self.pos += (goal - self.pos) * min(1.0, dt * 0.3)
        want = 0.0 if self.gone else (1.0 if d < 55 else 0.0)
        self.fade += (want - self.fade) * min(1.0, dt * (1.2 if want > self.fade else 2.0))
        return d

    def parts(self, t, game):
        a = 0.85 * self.fade
        if a < 0.01:
            return []
        bob = 0.3 * math.sin(t * 0.9 + self.phase)
        root = glm.rotate(T(self.pos.x, self.pos.y + 0.4 + bob, self.pos.z), self.yaw, UP)
        root = glm.rotate(root, 0.05 * math.sin(t * 0.6 + self.phase), Z)
        pale, glow = (0.06, 0.058, 0.062), (0.0, 0.0, 0.0)          # DARK shades, not pale (Miro, 9 Dec)
        if self.kind == "daughter":
            model = models.get("ghost daughter", game.tex["white"])
            m = glm.scale(root, glm.vec3(self.scale * 1.75 / model.size.y))
            return [Part(mesh, m, mat.albedo, pale, glow, alpha=a) for mesh, mat in model.parts]
        L = StoryGhost.LADY
        body = glm.scale(root, glm.vec3(self.scale))
        out = [Part(L["body"], body, "white", pale, glow, alpha=a)]
        for side in (1, -1):
            up = self.raise_arms
            sh = glm.rotate(T(side * 0.16, 1.38, 0, body), side * (0.75 + 0.6 * up), Z)
            sh = glm.rotate(sh, -0.5 * up + 0.08 * math.sin(t * 0.8 + side), X)
            if side == -1:
                sh = glm.scale(sh, glm.vec3(-1, 1, 1))
            out.append(Part(L["arm"], sh, "white", pale, glow, alpha=a))
        return out


# ======================================================================
class Ride:
    BASE_SPEED = 11.0
    BURST_SPEED = 16.0

    def __init__(self, game):
        self.game = game
        self.world = game.world
        tr = self.world.track
        self.track = tr
        self.s = 4.0
        self.speed = 0.0
        self.start_delay = 3.0                       # a moment on the platform before it rolls
        self.time = 0.0
        self.narr_i = 0
        self.next_clack = 11.0
        self.pending = []                            # [(time, sound, volume)]
        self.creak_timer = 3.0
        self.screech_cool = 0.0
        self.crashed = None
        self.prev_yaw = tr.yaw(self.s)
        self.wheel = 0.0
        self.torch = glm.vec3(0)
        self.torch_power = 1.0
        # the cart's motion: damped SPRINGS (lean in curves, bumps, knocks)
        self.lean, self.lean_v = 0.0, 0.0
        self.pitch_k, self.pitch_v = 0.0, 0.0
        self.bump, self.bump_v = 0.0, 0.0
        self.sway, self.sway_v = 0.0, 0.0
        self.bars = 0.0                              # the black cinema bars (0..1)
        b1, b2 = tr.ranges("B")
        self.reveal = (b1[0] - 10, b1[0] + 30, b1[1] + 10)               # fog thins: the far castle
        self.dragon_s = b1[1] + 40
        self.dragon_done = False
        self.burst = (self.world.collapse[0] - 8, self.world.collapse[1] + 20)
        hair = tr.ranges("L")[1]
        # the sudden FOG SURGE, mid-ride (the same weather as Chapters I and II, darker): it rolls
        # in on the second ledge, after the dragon, and thins again over the last bridge (Miro, 9 Dec)
        self.surge_at = (hair[0] + 50.0, hair[1] + 15.0)
        self.surge_started = False
        self.collapse_warned = False
        # camera SHOTS: (from s, to s, what to look at, how strongly)
        far = self.world.far_castle
        self.shots = [
            (4.0, 22.0, lambda: self.cart_point(0.0, 1.2, 0.0), 1.0, "front"),
            (self.reveal[0] + 5, self.reveal[1] + 25, lambda: far, 1.0, None),
            (self.world.collapse[0] + 18, self.world.collapse[0] + 48,
             lambda: tr.pos(self.world.collapse[0] + 4) - glm.vec3(0, 6, 0), 0.9, None),
            (tr.length - 70, tr.length - 8, lambda: self.game.world.castle_center, 0.8, None),
        ]
        # the ghosts along the line (the white lady and the ghost daughter)
        rng = np.random.default_rng(9)
        self.ghosts = []
        s = 60.0
        while s < tr.length - 40:
            m = self.world.frame(s)
            o = self.world.outward(s)
            bridge = tr.kind[tr.i(s)] == "B"
            if bridge:
                side = 1.0 if rng.random() < 0.5 else -1.0
                q = glm.vec3(m * glm.vec4(side * float(rng.uniform(5.5, 11)), float(rng.uniform(-1.0, 2.5)), 0, 1))
            else:                                                         # over the drop, on the gorge side
                q = glm.vec3(m * glm.vec4(-o * float(rng.uniform(5, 10)), float(rng.uniform(-0.5, 2.0)), 0, 1))
            self.ghosts.append(StoryGhost("daughter", q, float(rng.uniform(0, 6.28)), float(rng.uniform(1.0, 1.25)),
                                          drifter=rng.random() < 0.3))
            s += float(rng.uniform(32, 48))
        # (Wren no longer stands on the rails for the cart to pass through her, and nothing turns
        #  icy: she only watches from beside the line - Miro, 9 Dec)
        cart = models.get("rail_cart_game", game.tex["white"])
        self.cart_k = 1.25                                                 # bigger, to fit the tall wraith
        self.cart_scale = 2.55 * self.cart_k / cart.size.z                # 3.2 m long
        self.cart_model = cart
        game.camera.yaw = tr.yaw(self.s)                                 # always from BEHIND (Miro, 9 Dec)
        game.camera.pitch = -0.12
        self.look = [0.0, 0.0]                                            # how far you have looked away
        game.camera.distance = game.camera.current = 5.2
        game.fog_mult = 1.0
        game.frost = 0.0
        game.surge = game.surge_target = 0.0
        game.surge_dark = 1.45                                           # the ride's surge is darker
        game.camera.roll = 0.0

    # ------------------------------------------------------------------
    def cart_point(self, x, y, z):
        return glm.vec3(self.trailer_matrix() * glm.vec4(x, y, z, 1))

    def trailer_matrix(self):
        tr = self.track
        p = tr.pos(self.s)
        f = tr.fwd(self.s)
        pitch = math.asin(max(-1.0, min(1.0, f.y)))
        m = glm.rotate(T(p.x, p.y - 0.17 + self.bump, p.z), tr.yaw(self.s), UP)      # wheels ON the rails
        m = glm.rotate(m, -pitch + self.pitch_k, X)
        m = T(self.sway, 0, 0, m)
        return glm.rotate(m, self.lean, Z)

    def spring(self, x, v, target, dt, stiff, damp):
        a = (target - x) * stiff - v * damp
        v += a * dt
        return x + v * dt, v

    def update(self, dt):
        g, tr = self.game, self.track
        self.time += dt
        rng = g.rng
        # ---- speed along the track ------------------------------------------
        if self.crashed is not None:
            self.crashed += dt
            if self.crashed > 2.6:
                g.camera.roll = 0.0
                g.finish_ride()             # loads the next chapter...
                return                      # ...so nothing of the ride may run after this
            target = 0.0
        elif self.start_delay > 0:
            self.start_delay -= dt
            target = 0.0
            if self.start_delay <= 0:
                g.sound("ride_crack", 0.35)
                self.pitch_v -= 0.25                                      # the cart lurches forward
        else:
            target = self.BASE_SPEED
            k = abs(float(tr.curv[tr.i(self.s + 8)]))                     # look a little ahead
            target = min(target, max(8.5, math.sqrt(9.0 / max(k, 1e-4))))  # it barely slows in curves
            if self.burst[0] < self.s < self.burst[1]:
                target = self.BURST_SPEED
            if self.s > tr.length - 45:
                target = 7.0                                              # far too fast to stop...
        acc = 2.6 if target > self.speed else 4.0
        old_speed = self.speed
        self.speed += max(-acc * dt, min(acc * dt, target - self.speed))
        if self.crashed is None:
            self.s += self.speed * dt
            if self.s >= tr.length - 3.4:                                 # the buffer stop
                self.s = tr.length - 3.4
                self.crashed = 0.0
                self.speed = 0.0
                self.pitch_v += 0.6                                       # it rocks forward against the stop
                self.bump_v += 0.12
                g.sound("ride_crack", 1.0)
                g.sound("ride_collapse", 0.5)
                g.hit_flash = 1.0
                g.fade_target = 1.0
        self.wheel += self.speed * dt / 0.38

        # ---- the cart's springs: realistic motion, no camera shake ------------
        k = float(tr.curv[tr.i(self.s)])
        lean_target = max(-0.28, min(0.28, -k * self.speed ** 2 * 0.09))
        self.lean, self.lean_v = self.spring(self.lean, self.lean_v, lean_target, dt, 30.0, 4.5)
        brake = (self.speed - old_speed) / max(dt, 1e-4)
        self.pitch_k, self.pitch_v = self.spring(self.pitch_k, self.pitch_v, -brake * 0.01, dt, 40.0, 6.0)
        self.bump, self.bump_v = self.spring(self.bump, self.bump_v, 0.0, dt, 120.0, 9.0)
        self.sway, self.sway_v = self.spring(self.sway, self.sway_v, 0.0, dt, 60.0, 7.0)
        if self.s > self.next_clack:                                      # a rail joint: a small kick
            self.next_clack += 11.0
            self.bump_v += 0.25 * min(1.0, self.speed / 8)
        if abs(k) > 0.035 and self.speed > 7:                             # sharp curve: the flanges bite
            if rng.random() < dt * 6:
                self.sway_v += float(rng.uniform(-0.6, 0.6))
                self.bump_v += float(rng.uniform(0.0, 0.25))
            for sx in (-0.55, 0.55):                                      # sparks from the wheels
                if rng.random() < dt * 25:
                    q = self.cart_point(sx, 0.1, float(rng.uniform(-1, 1)))
                    g.particles.emit(q, 2, (0.05, 0.02, 0.05), -tr.fwd(self.s) * self.speed * 0.3 + glm.vec3(0, 1.2, 0),
                                     (1.2, 0.8, 1.2), (1.0, 0.7, 0.3, 1.0), 0.45, 0.03)

        # ---- the player rides IN the cart (HIERARCHY: cart x offset) -----------
        m = self.trailer_matrix()
        p = g.player
        yaw = tr.yaw(self.s)
        self.prev_yaw = yaw
        vel = tr.fwd(self.s) * self.speed
        p.air = (-vel.x * 0.9, 0.0, -vel.z * 0.9)                        # the cape streams back in the wind
        # THE CAMERA stays BEHIND the wraith, looking down the line (Miro, 9 Dec: "always
        # from behind - it goes around a lot and that is confusing").  You may look round
        # with the mouse, but the view eases back behind you by itself.
        if not g.selftest:
            y0, p0 = g.camera.yaw, g.camera.pitch
            g.camera.mouse(g.mouse_dx, g.mouse_dy)
            self.look[0] += g.camera.yaw - y0
            self.look[1] += g.camera.pitch - p0
        g.mouse_dx = g.mouse_dy = 0.0
        back = math.exp(-dt * 1.2)
        self.look = [max(-2.0, min(2.0, self.look[0])) * back, max(-0.5, min(0.5, self.look[1])) * back]
        if not hasattr(self, "cam_yaw"):
            self.cam_yaw = yaw
        d = (yaw - self.cam_yaw + math.pi) % (2 * math.pi) - math.pi
        self.cam_yaw += d * min(1.0, dt * 3.0)                            # (smooth through the sharp turns)
        g.camera.yaw = self.cam_yaw + self.look[0]
        g.camera.pitch = -0.12 + self.look[1]
        p.update(dt, 0, 0, False, yaw, g.camera.pitch, self.world)      # the wraith faces the way you ride
        p.pos = glm.vec3(glm.scale(m, glm.vec3(self.cart_k)) * glm.vec4(0.0, 0.32, 0.0, 1))
        # the wraith leans and tips WITH the cart, so it never pokes out through the sides in the
        # hard curves (Miro, 9 Dec)
        f_ = tr.fwd(self.s)
        p.yaw = tr.yaw(self.s)
        p.tilt = (-math.asin(max(-1.0, min(1.0, f_.y))) + self.pitch_k, self.lean)
        self.world.deck_y = p.pos.y
        # camera SHOTS: the view turns by itself to show what matters (you can still look)
        for s0, s1, look_at, weight, mode in ():                         # (no automatic turns any more)
            if s0 <= self.s <= s1:
                fade_in = smooth((self.s - s0) / 6.0) * smooth((s1 - self.s) / 6.0)
                tgt = look_at()
                cam = g.camera.position
                want_yaw = math.atan2(tgt.x - cam.x, tgt.z - cam.z)
                want_pitch = math.atan2(tgt.y - cam.y, max(1.0, math.hypot(tgt.x - cam.x, tgt.z - cam.z)))
                d = (want_yaw - g.camera.yaw + math.pi) % (2 * math.pi) - math.pi
                g.camera.yaw += d * min(1.0, dt * 1.6 * weight * fade_in)
                g.camera.pitch += (max(-0.6, min(0.6, want_pitch)) - g.camera.pitch) * min(1.0, dt * 1.2 * weight * fade_in)
        dist = 5.0 if tr.kind[tr.i(self.s)] == "B" else 3.9                # wider on the bridges
        g.camera.distance += (dist - g.camera.distance) * min(1.0, dt * 0.8)
        g.camera.update(dt, p, self.world)
        g.camera.roll = self.lean * 0.55                                  # the view leans with the cart
        p.parts()
        burst = 1.0 if self.burst[0] < self.s < self.burst[1] else 0.0
        g.camera.fov += ((58 + 12 * burst) - g.camera.fov) * min(1.0, dt * 1.5)
        self.bars += ((0.0 if self.crashed is not None and self.crashed > 1.5 else 1.0) - self.bars) * min(1.0, dt * 0.8)

        # ---- the torch on the cart -------------------------------------------
        mk = glm.scale(m, glm.vec3(self.cart_k))
        self.torches = [glm.vec3(mk * glm.vec4(sx * TORCH_X, 1.92, 0.15, 1)) for sx in (-1, 1)]
        self.torch = (self.torches[0] + self.torches[1]) * 0.5
        for tip in self.torches:     # the SAME fire as Chapter III's wall torches (Miro, 9 Dec), riding with the cart
            n = int(dt * 50 * self.torch_power + rng.random())
            if n:
                g.particles.emit(tip, n, (0.07, 0.02, 0.07), vel * 0.85 + glm.vec3(0, 1.1, 0), (0.15, 0.3, 0.15),
                                 (1.0, 0.38 + 0.18 * rng.random(), 0.08, 0.8), 0.4, 0.15)
            if rng.random() < dt * 3:
                g.particles.emit(tip + glm.vec3(0, 0.2, 0), 1, (0.1, 0.05, 0.1), vel * 0.7 + glm.vec3(0, 1.8, 0),
                                 (0.4, 0.6, 0.4), (1.0, 0.6, 0.2, 1.0), 1.6, 0.025)
        lights = [l for l in self.world.point_lights if l[0] != "torch"]
        lights.append(("torch", self.torch + glm.vec3(0, 0.2, 0)))
        self.world.point_lights = lights

        # ---- the ghosts ---------------------------------------------------------
        closest = 99.0
        i0, i1 = tr.i(self.s - 40), tr.i(self.s + 60)
        seg = tr.p[i0:i1 + 1:8]
        for gh in self.ghosts:
            tp = None
            if gh.drifter:
                kk = int(np.argmin(((seg - np.array(gh.home)) ** 2).sum(axis=1)))
                tp = glm.vec3(*seg[kk])
            d = gh.update(dt, self.time, p.pos, tp)
            if gh.fade > 0.3:
                closest = min(closest, d)
        g.danger = max(0.0, 1.0 - closest / 12.0) * 0.7
        self.torch_power += ((0.4 if closest < 9 else 1.0) - self.torch_power) * min(1.0, dt * 2)

        # ---- the fog surge rolls in, suddenly ------------------------------------
        f0, f1 = self.surge_at
        if not self.surge_started and self.s > f0:
            self.surge_started = True
            g.sound("ride_whisper", 0.8)                                 # the fog brings voices...
            self.pending.append((self.time + 5.0, "ride_scream", 0.45))   # ...and, far off, Wren screams
        g.surge_target = 1.0 if f0 < self.s < f1 else 0.0
        g.surge += (g.surge_target - g.surge) * min(1.0, dt * (0.9 if g.surge_target > g.surge else 0.3))

        # ---- the fog thins: the far castle ---------------------------------------
        r0, r1, r2 = self.reveal
        clear = smooth((self.s - r0) / (r1 - r0)) if self.s < r1 else 1.0 - smooth((self.s - r1) / (r2 - r1))
        g.fog_mult = 1.0 - 0.6 * clear

        # ---- the dragon --------------------------------------------------------
        if not self.dragon_done and self.s > self.dragon_s:
            self.dragon_done = True
            g.scares.start_swoop(target=tr.pos(self.s + self.speed * 2.3), fwd=tr.fwd(self.s))
        g.scares._update_swoop(dt)
        g.blobs = self.dragon_blobs()

        # ---- the bridge collapses behind you -----------------------------------
        if not self.collapse_warned and self.s > self.world.collapse[0] - 12:
            self.collapse_warned = True
            g.sound("ride_crack", 1.0)                                   # the timbers give
            self.bump_v += 0.5
        for piece in self.world.falling:
            if not piece.get("started") and self.s > piece["s"] + 6.0:     # (once per piece!)
                piece["t"] = -piece["delay"] - 0.01
                piece["started"] = True
                g.sound("ride_collapse", 0.9, piece["centre"])
                self.bump_v += 0.12                                     # a small jolt, not a jump
            if piece.get("started"):
                piece["t"] += dt
        if self.burst[0] < self.s < self.burst[1]:
            for _ in range(int(dt * 40)):                                # wind streaks rushing past
                q = g.camera.position + g.camera.front * float(rng.uniform(2, 9)) + glm.vec3(*rng.uniform(-3, 3, 3))
                g.particles.emit(q, 1, (0, 0, 0), -vel * 1.5, (0.3, 0.3, 0.3), (0.7, 0.75, 0.8, 0.22), 0.4, 0.03,
                                 additive=False)
        g.camera.shake = 0.0                                              # never a random shake in this film

        # ---- sound -------------------------------------------------------------
        # (the rails, creak, wind and Wren's humming are loops: main.py update_audio)
        self.hum = max(0.0, 1.0 - closest / 30.0)
        for item in list(self.pending):
            if self.time >= item[0]:
                self.pending.remove(item)
                g.sound(item[1], item[2])

        # ---- the spirit's words (subtitles in the cinema bars) ------------------
        if self.narr_i < len(NARRATION) and self.s > NARRATION[self.narr_i][0] and g.caption is None:
            # (waits for the last line to be SPOKEN to the end: main.py holds the caption till then)
            g.caption = [NARRATION[self.narr_i][1], 7.0]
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

    def trailer_parts(self):
        """The rusty mine cart (Sketchfab, reduced in Blender) and the torch on its pole."""
        m = self.trailer_matrix()
        cm = glm.scale(m, glm.vec3(self.cart_scale))
        m = glm.scale(m, glm.vec3(self.cart_k))                           # the torch pole grows with the cart
        out = [Part(mesh, cm, "metal", (0.5, 0.4, 0.34)) for mesh, mat in self.cart_model.parts]   # rusty iron
        k = self.torch_power
        t = self.time
        for sx in (-1, 1):                                   # two short torches, on the left and right sides
            # the pole is BOLTED to the outside of the cart's side wall (it hung in the air before -
            # Miro, 10 Dec): it runs down the wall, held by two iron clamps
            out.append(Part("cyl", glm.scale(T(sx * TORCH_X, 0.45, 0.15, m), glm.vec3(0.06, 1.32, 0.06)), "metal", (0.3, 0.28, 0.27)))
            for cy in (0.7, 1.12):
                out.append(Part("box", glm.scale(T(sx * (TORCH_X - 0.035), cy, 0.15, m), glm.vec3(0.11, 0.05, 0.1)),
                                "metal", (0.22, 0.2, 0.19)))
            out.append(Part("cyl", glm.scale(T(sx * TORCH_X, 1.74, 0.15, m), glm.vec3(0.2, 0.13, 0.2)), "metal", (0.3, 0.28, 0.27)))
            # (the flame itself is particles: Ride.update, like Chapter III's torches)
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
        g.scene.set_vec3("rimColor", (0.13, 0.13, 0.14))             # a faint grey edge, no blue
        for gh in self.ghosts:
            if gh.fade > 0.02 and glm.length(gh.pos - g.camera.position) < 80 and g.in_view(gh.pos, 4.0):
                g.draw_parts(gh.parts(self.time, g))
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
