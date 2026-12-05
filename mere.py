"""mere.py - Chapter II, THE FROZEN MERE.

The marsh at the foot of the castle mountain froze the night Lady Elinor drowned.
Three soul flames, stolen by the lord, are hidden INSIDE three of the mere's seven
landmarks - under an overturned boat, inside the old bell, upstairs in Wren's tower...
The greater spirit cannot say where they are: it was bound with riddles, so it speaks
only in riddles.  Every riddle is TRUE: it names the landmark AND where inside it to look.

    SITES        the seven landmarks (where they stand, their map symbol, their riddle)
    build_sites  builds them; each builder returns where its flame would hide
    Seals        the game side: which three landmarks hide a flame (random each game),
                 the spirit's lines, taking a flame (just reach it), drawing the flames
"""
import math

import glm

import meshes as M

IDENTITY = glm.mat4(1.0)
UP = glm.vec3(0, 1, 0)

# name: (x, z as a fraction of the map's half size, clear radius, map symbol, riddle)
SITES = {
    "boat": ((-0.55, -0.45), 9.0, "boat",
             "It bore the living o'er the water and ne'er returned for them. Now it lieth upon its back, "
             "and the ice holdeth it fast. Look beneath that which shall never sail again."),
    "bell": ((0.55, -0.55), 8.0, "bell",
             "It hath a tongue yet no mouth. It called the village unto prayer... and then unto the water. "
             "Stand beneath the voice that hangeth and singeth not, and look up into it."),
    "lady": ((-0.6, 0.15), 8.0, "statues",
             "She standeth where she was lost, weeping tears of stone that never fall. "
             "What she guardeth lieth behind her, in the little house of stone at her back."),
    "pier": ((0.6, 0.05), 9.0, "pier",
             "A road of bones, fashioned of wood. It walketh into the water, and there it endeth. "
             "Go where the road gave up, and look beneath its last boards."),
    "oak": ((0.05, -0.2), 9.0, "oak",
             "Eldest of all my children, the tallest thing here that is not stone. "
             "Its heart was eaten hollow long ago; look into its heart."),
    "stones": ((-0.35, 0.6), 9.0, "stones",
               "Seven stand in a ring and speak not; their names were buried with them. "
               "In their midst is a house for the dead with a roof of one stone. Look within."),
    "tower": ((0.45, 0.6), 10.0, "watchtower",
              "The maid kept watch for her father from on high, each night, until she watched no more. "
              "Climb the stair of her tower to the empty window."),
}

INTRO_LINES = [
    "Now mayst thou answer me, and I shall hear thee. We are bound, thou and I.",
    "Three souls the lord hid in this frozen place, each within something, as a pearl within its shell.",
    "I may not tell thee where they lie. In riddles was I bound, and in riddles alone may I speak.",
]
TAKEN_LINES = [
    "One soul is with thee... I remember the sky.",
    "Two. My roots reach the castle once more. Make haste - they feel it also.",
    "The third. The gate standeth open now. Come thou to the castle. Come unto me.",
]


def T(x, y, z, m=IDENTITY):
    return glm.translate(m, glm.vec3(x, y, z))


# ======================================================================
# building the landmarks (called by World._build_landmarks)
# ======================================================================
def build_sites(w):
    """Build every landmark.  w.seal_spots[name] = (where its flame hides, how far above
    or below the wraith's floor you may be and still reach it)."""
    w.seal_spots = {}
    for name in SITES:
        c = w.corner_spots[name]
        w.seal_spots[name] = BUILDERS[name](w, c)


def _toward_path(c):
    d = glm.vec3(-c.x, 0, -c.z)
    return glm.normalize(d) if glm.length(d) > 1e-3 else glm.vec3(0, 0, 1)


def _gy(w, x, z):
    """Standing height: the ground, or the ice where the ground dips under it."""
    return w.walk_height(x, z)


def _boat(w, c):
    """A rowboat lying UPSIDE DOWN on the ice, one end propped on a rock so a little
    light leaks out from under it.  The flame hides beneath the hull."""
    rng = w.rng
    yaw = float(rng.uniform(0, 6.28))
    y = _gy(w, c.x, c.z)
    base = glm.rotate(T(c.x, y + 0.85, c.z), yaw, UP)
    base = glm.rotate(base, 0.12, glm.vec3(1, 0, 0))                 # the bow end lifted on a rock
    base = glm.rotate(base, math.pi, glm.vec3(0, 0, 1))              # keel up
    L = 4.2
    w.add("old_wood", M.transform(M.box(1.0, 0.1, L * 0.9, uv_scale=0.5), T(0, 0.05, 0, base)))   # bottom (now the top)
    for side in (-1, 1):
        for k, (h, tilt) in enumerate(((0.32, 0.35), (0.66, 0.5))):  # two planks per side, flaring out
            m = glm.rotate(T(side * (0.55 + 0.1 * k), h, 0, base), side * tilt, glm.vec3(0, 0, 1))
            w.add("old_wood", M.transform(M.box(0.08, 0.36, L * (0.95 - 0.08 * k), uv_scale=0.5), m))
        for end in (-1, 1):                                          # the hull closes towards bow and stern
            m = glm.rotate(T(side * 0.32, 0.45, end * L * 0.5, base), side * end * 0.6, UP)
            w.add("old_wood", M.transform(M.box(0.08, 0.7, 0.9, uv_scale=0.5), m))
    bow = glm.vec3(glm.rotate(T(c.x, y, c.z), yaw, UP) * glm.vec4(0, 0, L * 0.45, 1))
    w.add("stone", M.transform(M.sphere(0.45, 9, 6), T(bow.x, y + 0.1, bow.z)))             # the rock under the bow
    oar = glm.rotate(T(c.x + 1.6, y + 0.08, c.z - 0.6), yaw + 0.4, UP)
    w.add("old_wood", M.transform(M.cylinder(0.04, 0.04, 2.2, 6), glm.rotate(oar, math.pi / 2, glm.vec3(1, 0, 0))))
    for k in range(-2, 3):
        q = glm.vec3(glm.rotate(T(c.x, 0, c.z), yaw, UP) * glm.vec4(0, 0, k * L / 5, 1))
        w.circles.append((q.x, q.z, 0.75))
    return glm.vec3(c.x, y + 0.35, c.z), 1.8


def _bell(w, c):
    """A village bell in a wooden frame with a little roof.  The flame hides INSIDE the
    bell: you only see it when you stand beneath and look up."""
    a = math.atan2(-c.x, -c.z)
    y = _gy(w, c.x, c.z)
    base = glm.rotate(T(c.x, y - 0.1, c.z), a, UP)
    for sx in (-1, 1):
        w.add("old_wood", M.transform(M.box(0.32, 4.8, 0.32, uv_scale=0.5), T(sx * 1.5, 2.4, 0, base)))
        for sz in (-1, 1):                                           # braces
            m = glm.rotate(T(sx * 1.5, 0.9, sz * 0.55, base), sz * 0.6, glm.vec3(1, 0, 0))
            w.add("old_wood", M.transform(M.box(0.18, 1.8, 0.18, uv_scale=0.5), m))
        q = glm.vec3(base * glm.vec4(sx * 1.5, 0, 0, 1))
        w.circles.append((q.x, q.z, 0.45))
    w.add("old_wood", M.transform(M.box(3.6, 0.36, 0.4, uv_scale=0.5), T(0, 4.6, 0, base)))
    for s in (-1, 1):
        m = glm.rotate(T(0, 5.15, s * 0.42, base), s * 0.7, glm.vec3(1, 0, 0))
        w.add("roof", M.transform(M.box(4.0, 0.08, 1.25), m))
    w.add("iron", M.transform(M.cylinder(0.1, 0.1, 0.35, 8), T(0, 4.1, 0, base)))
    w.add("iron", M.transform(M.cylinder(0.62, 0.3, 1.05, 18, caps=False), T(0, 3.05, 0, base)))   # the bell (open below)
    w.add("iron", M.transform(M.sphere(0.32, 12, 8), T(0, 4.05, 0, base)))
    return glm.vec3(c.x, y + 3.5, c.z), 4.5


def _lady(w, c):
    """Lady Elinor's statue on a plinth, candle stubs at her feet - and behind her, a
    small stone shrine (three walls and a roof) where the flame hides."""
    rng = w.rng
    to_path = _toward_path(c)
    yaw = math.atan2(to_path.x, to_path.z)
    y = _gy(w, c.x, c.z)
    w.add("bricks", M.transform(M.box(1.8, 0.8, 1.8, uv_scale=0.5), T(c.x, y + 0.3, c.z)))
    w.place_model("old statue", c.x, c.z, height=3.3, yaw=yaw, sink=-0.65)
    for k in range(7):                                               # candle stubs, long burnt out
        ang = yaw + (k - 3) * 0.32
        q = c + glm.vec3(math.sin(ang), 0, math.cos(ang)) * 1.55
        h = float(rng.uniform(0.12, 0.35))
        w.add("wax", M.transform(M.cylinder(0.06, 0.055, h, 8), T(q.x, _gy(w, q.x, q.z), q.z)))
    w.circles.append((c.x, c.z, 1.2))
    back = c - to_path * 3.4                                         # the shrine, behind her, open to the back
    m = glm.rotate(T(back.x, y, back.z), yaw, UP)
    for sx in (-1, 1):
        w.add("bricks", M.transform(M.box(0.3, 2.2, 1.6, uv_scale=0.5), T(sx * 0.85, 1.1, 0, m)))
        q = glm.vec3(m * glm.vec4(sx * 0.85, 0, 0, 1))
        w.circles.append((q.x, q.z, 0.35))
    w.add("bricks", M.transform(M.box(2.0, 2.2, 0.3, uv_scale=0.5), T(0, 1.1, 0.75, m)))        # its back faces her
    w.add("roof", M.transform(M.box(2.4, 0.15, 2.1), glm.rotate(T(0, 2.3, 0, m), 0.12, glm.vec3(1, 0, 0))))
    w.add("bricks", M.transform(M.box(1.4, 0.5, 0.8, uv_scale=0.5), T(0, 0.25, 0.25, m)))       # a little altar
    q = glm.vec3(m * glm.vec4(0, 0, 0.3, 1))
    w.circles.append((q.x, q.z, 0.5))
    f = glm.vec3(m * glm.vec4(0, 0.95, 0.25, 1))
    return f, 1.8


def _pier(w, c):
    """A wooden pier walking out onto the ice; it breaks off halfway.  The flame hides
    under its last boards, down on the ice."""
    rng = w.rng
    out = -_toward_path(c)                                           # away from the path, onto the mere
    yaw = math.atan2(out.x, out.z)
    side = glm.vec3(out.z, 0, -out.x)
    top = _gy(w, c.x, c.z) + 0.75
    n = 9
    last = c
    for k in range(n):
        q = c + out * (k * 1.1 - 4.0)
        if k >= 7 or (k == 5 and rng.random() < 0.7):
            continue                                                  # gone
        sag = 0.0 if k < 5 else -0.18 * (k - 4)
        m = glm.rotate(T(q.x, top + sag, q.z), yaw, UP)
        m = glm.rotate(m, float(rng.uniform(-0.04, 0.04)) + (0.12 if k == 6 else 0.0), glm.vec3(0, 0, 1))
        w.add("old_wood", M.transform(M.box(2.2, 0.1, 1.0, uv_scale=0.5), m))
        last = q
        if k % 2 == 0:
            for sx in (-1, 1):
                p = q + side * sx * 1.05
                g = w.ground(p.x, p.z)
                w.add("old_wood", M.transform(M.cylinder(0.11, 0.1, top - g + 0.5, 7), T(p.x, g - 0.1, p.z)))
                w.circles.append((p.x, p.z, 0.25))
    return glm.vec3(last.x, _gy(w, last.x, last.z) + 0.3, last.z), 1.8


def _oak(w, c):
    """The oldest tree: a huge dead oak.  Its heart is hollow: a dark opening at the
    foot of the trunk, framed by thick roots, and the flame deep inside."""
    rng = w.rng
    r = w._bare_tree(c.x, c.z, 17.0)
    w.circles.append((c.x, c.z, r + 0.2))
    w.tree_circles.add((c.x, c.z, r + 0.2))
    y = w.ground(c.x, c.z)
    to_path = _toward_path(c)
    side = glm.vec3(to_path.z, 0, -to_path.x)
    mouth = c + to_path * (r * 0.55)
    w.add("char", M.transform(M.sphere(1.0, 12, 8),                  # the dark hollow
                              glm.scale(glm.rotate(T(mouth.x, y + 0.75, mouth.z), math.atan2(to_path.x, to_path.z), UP),
                                        glm.vec3(0.75, 0.95, 0.45))))
    for k in range(5):                                               # roots like ribs around the opening
        a = (k - 2) * 0.45
        d = glm.normalize(to_path * math.cos(a) + side * math.sin(a))
        p0 = c + d * (r * 0.8) + glm.vec3(0, y + 1.3 + rng.uniform(-0.2, 0.3), 0)
        p1 = c + d * (r + 1.6) + glm.vec3(0, y - 0.2, 0)
        w.add("dead_bark", M.segment(p0, p1, 0.32, 0.12, 7, 1.0))
    f = c + to_path * (r * 0.45)
    return glm.vec3(f.x, y + 0.75, f.z), 1.8


def _stones(w, c):
    """Seven standing stones in a ring, and in their middle a DOLMEN - two stones with a
    great flat stone laid across them: a house for the dead.  The flame is inside."""
    rng = w.rng
    for k in range(7):
        a = k * 2 * math.pi / 7 + 0.2
        q = c + glm.vec3(math.cos(a), 0, math.sin(a)) * 5.0
        h = float(rng.uniform(2.4, 3.6))
        m = glm.rotate(T(q.x, _gy(w, q.x, q.z) - 0.3, q.z), -a, UP)
        m = glm.rotate(m, float(rng.uniform(-0.12, 0.12)), glm.vec3(0, 0, 1))
        w.add("stone", M.transform(M.box(1.0, h, 0.6, uv_scale=0.5), T(0, h / 2, 0, m)))
        w.circles.append((q.x, q.z, 0.7))
    y = _gy(w, c.x, c.z)
    a = float(rng.uniform(0, 6.28))
    m = glm.rotate(T(c.x, y - 0.1, c.z), a, UP)
    for sx in (-1, 1):
        w.add("stone", M.transform(M.box(0.45, 1.5, 1.6, uv_scale=0.5), T(sx * 0.85, 0.75, 0, m)))
        q = glm.vec3(m * glm.vec4(sx * 0.85, 0, 0, 1))
        w.circles.append((q.x, q.z, 0.5))
    w.add("stone", M.transform(M.box(0.45, 1.3, 0.4, uv_scale=0.5), T(0, 0.65, -0.7, m)))       # closed at the back
    w.add("stone", M.transform(M.box(2.6, 0.35, 2.1, uv_scale=0.5), glm.rotate(T(0, 1.65, 0, m), 0.07, glm.vec3(0, 0, 1))))
    return glm.vec3(c.x, y + 0.55, c.z), 1.8


def _tower(w, c):
    """WREN'S TOWER, built from the castle's own brick kit (keep.py): an 8 x 8 m tower of
    two floors.  A doorway faces the path; inside, a stone stair climbs through a hole in
    the upper floor; upstairs, an empty window - and the flame.  w.floors gets a function
    that says how high you stand anywhere in it (downstairs / on the stair / upstairs)."""
    import keep
    to_path = _toward_path(c)
    door_dir = max(((1, 0), (-1, 0), (0, 1), (0, -1)), key=lambda d: d[0] * to_path.x + d[1] * to_path.z)
    yaw = math.atan2(door_dir[0], door_dir[1])                       # local +z = towards the door
    y0 = w.ground(c.x, c.z)
    H = keep.WALL_H
    base = glm.rotate(T(c.x, y0, c.z), yaw, UP)
    tint = (0.6, 0.6, 0.64)
    for level in (0, 1):
        for cx in (-2, 2):
            for cz in (-2, 2):
                if level == 0:
                    keep.add_kit(w, "floor", T(cx, -0.14, cz, base), tint=tint)
                for n in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    if (n[0] and n[0] * cx < 0) or (n[1] and n[1] * cz < 0):
                        continue                                         # an inner edge: no wall
                    e = glm.vec3(cx + n[0] * 2.0, 0, cz + n[1] * 2.0)
                    o = e - glm.vec3(n[0], 0, n[1]) * keep.WALL_IN
                    door = level == 0 and n == (0, 1) and cx == -2       # the way in
                    window = level == 1 and n == (0, -1) and cx == 2     # the empty window
                    if door or window:
                        m = glm.rotate(T(o.x, level * H, o.z, base), keep.yaw_for((-n[0], -n[1])), UP)
                        keep.add_kit(w, "doorway", m, minimap=False, tint=tint)
                    else:
                        m = glm.rotate(T(o.x, level * H, o.z, base), keep.yaw_for(n), UP)
                        keep.add_kit(w, "wall", m, minimap=False, tint=tint)
    # the OUTSIDE: straight stone walls round the kit's vaults, with the door and the
    # empty window cut out, and battlements on top - so it looks like a tower from outside
    top = 2 * H + 1.2
    R_ = 4.45

    def shell(x0, x1, y_0, y_1, z0, z1):
        w.add("bricks", M.transform(M.box(x1 - x0, y_1 - y_0, z1 - z0, uv_scale=0.35),
                                    T((x0 + x1) / 2, (y_0 + y_1) / 2, (z0 + z1) / 2, base)))
    shell(-R_, -R_ + 0.35, -0.2, top, -R_, R_)                                   # west
    shell(R_ - 0.35, R_, -0.2, top, -R_, R_)                                     # east
    shell(-R_, -2.85, -0.2, top, R_ - 0.35, R_)                                  # door side, around the door
    shell(-1.15, R_, -0.2, top, R_ - 0.35, R_)
    shell(-2.85, -1.15, 3.4, top, R_ - 0.35, R_)
    shell(-R_, R_, -0.2, H + 0.4, -R_, -R_ + 0.35)                               # window side, below it
    shell(-R_, 1.15, H + 0.4, top, -R_, -R_ + 0.35)
    shell(2.85, R_, H + 0.4, top, -R_, -R_ + 0.35)
    shell(1.15, 2.85, H + 3.4, top, -R_, -R_ + 0.35)
    for k in range(5):                                                           # battlements
        a = -R_ + 0.5 + k * (2 * R_ - 1.0) / 4
        for (x, z) in ((a, -R_ + 0.2), (a, R_ - 0.2), (-R_ + 0.2, a), (R_ - 0.2, a)):
            shell(x - 0.4, x + 0.4, top, top + 0.8, z - 0.25, z + 0.25)
    # the upper floor (with a hole for the stair) and the roof
    for (x0, x1, z0, z1) in ((-4.0, -1.0, -4.0, 4.0), (1.0, 4.0, -4.0, 4.0), (-1.0, 1.0, -4.0, -2.4)):
        w.add("bricks", M.transform(M.box(x1 - x0, 0.3, z1 - z0, uv_scale=0.5), T((x0 + x1) / 2, H - 0.15, (z0 + z1) / 2, base)))
    w.add("bricks", M.transform(M.box(8.9, 0.4, 8.9, uv_scale=0.4), T(0, 2 * H + 1.0, 0, base)))   # the roof
    # the stair: from the door side (z = +3) up to the hole's far end (z = -2.4)
    n_steps = 16
    z_start, z_end = 3.2, -2.4
    for k in range(n_steps):
        z = z_start + (z_end - z_start) * (k + 0.5) / n_steps
        h = H * (k + 1) / n_steps
        w.add("bricks", M.transform(M.box(1.8, h, abs(z_end - z_start) / n_steps + 0.02, uv_scale=0.5),
                                    T(0, h / 2, z, base)))
    # walls: COLLISION (with a gap at the door) and tall boxes for the camera
    inv = glm.inverse(base)
    door_x = -2.0
    seg = []
    for (x0, x1, z0, z1) in ((-4.3, 4.3, -4.3, -3.8), (-4.3, -3.8, -4.3, 4.3), (3.8, 4.3, -4.3, 4.3),
                             (-4.3, door_x - 0.62, 3.8, 4.3), (door_x + 0.62, 4.3, 3.8, 4.3)):
        pts = [glm.vec3(base * glm.vec4(x, 0, z, 1)) for x in (x0, x1) for z in (z0, z1)]
        xs, zs = [p.x for p in pts], [p.z for p in pts]
        seg.append((min(xs), max(xs), min(zs), max(zs)))
    w.boxes += seg
    w.tall_boxes = getattr(w, "tall_boxes", []) + [b + (y0 + 2 * H,) for b in seg]

    def floor(x, z, y):
        """How high you stand at (x, z) inside the tower; None outside it."""
        p = inv * glm.vec4(x, 0, z, 1)
        lx, lz = p.x, p.z
        if abs(lx) > 4.0 or abs(lz) > 4.0:
            return None
        yy = y0 if y is None else y
        if abs(lx) < 0.9 and z_end <= lz <= z_start + 0.4:            # on the stair?
            ramp = y0 + H * min(1.0, max(0.0, (z_start - lz) / (z_start - z_end)))
            if yy + 1.0 >= ramp:                                         # you are ON it (not under it)
                return ramp
        return y0 + H if yy > y0 + H * 0.6 else y0                    # upstairs or downstairs

    w.floors = getattr(w, "floors", []) + [floor]
    flame = glm.vec3(base * glm.vec4(2.0, H + 1.0, -2.9, 1))           # upstairs, by the empty window
    return flame, 1.8


BUILDERS = {"boat": _boat, "bell": _bell, "lady": _lady, "pier": _pier, "oak": _oak,
            "stones": _stones, "tower": _tower}


# ======================================================================
# the game side
# ======================================================================
class Seals:
    """The three hidden soul flames.  Reach one and it is yours."""
    REACH = 1.6                 # how close (sideways) you must come

    def __init__(self, game):
        self.game = game
        w = game.world
        names = list(SITES)
        self.names = [str(n) for n in game.rng.choice(names, 3, replace=False)]   # random each game
        self.pos, self.tall = {}, {}
        for n in self.names:
            self.pos[n], self.tall[n] = w.seal_spots[n]
        self.broken = set()
        self.near = None                      # (kept for the HUD: nothing to hold any more)
        self.hold = 0.0
        self.BREAK_TIME = 1.0
        self.queue = []                       # the spirit's lines: [seconds to wait, text, seconds shown]
        t = 2.5
        for line in INTRO_LINES:
            self.queue.append([t, line, 6.0])
            t = 0.4
        self.queue.append([0.4, self.riddle_text(), 11.0])

    # ---- what the spirit says ----------------------------------------------
    def target(self):
        """The flame the spirit's riddle points to: the first one not taken yet."""
        for n in self.names:
            if n not in self.broken:
                return n
        return None

    def riddle_text(self):
        n = self.target()
        return SITES[n][3] if n else TAKEN_LINES[-1]

    def repeat_riddle(self):
        if self.game.caption is None or self.queue == []:
            self.queue = [[0.0, self.riddle_text(), 11.0]]

    def _speak(self, dt):
        g = self.game
        if not self.queue or g.caption is not None:
            return
        self.queue[0][0] -= dt
        if self.queue[0][0] <= 0:
            _, text, dur = self.queue.pop(0)
            g.caption = [text, dur]
            g.caption_total = dur

    # ---- per frame ---------------------------------------------------------------
    def update(self, dt, holding_e=False):
        g = self.game
        self._speak(dt)
        p = g.player.pos
        for n in self.names:
            if n in self.broken:
                continue
            f = self.flame_pos(n)
            d = math.hypot(f.x - p.x, f.z - p.z)
            if d < 12.0 and g.rng.random() < dt * 30:                 # it flickers (only seen up close)
                g.particles.emit(f, 1, (0.04, 0.03, 0.04), (0, 0.7, 0), (0.12, 0.25, 0.12),
                                 (0.5, 0.75, 1.0, 0.9), 0.6, 0.12)
            if d < self.REACH and abs(f.y - (p.y + 1.0)) < self.tall[n]:
                self.take(n)

    def take(self, n):
        g = self.game
        self.broken.add(n)
        f = self.flame_pos(n)
        g.particles.emit(f, 90, (0.2, 0.2, 0.2), (0, 1.0, 0), (2.2, 2.0, 2.2), (0.55, 0.8, 1.0, 1.0), 1.6, 0.08)
        g.sound("chime", 0.9)
        g.flames_taken += 1
        k = len(self.broken)
        g.caption = None
        self.queue = [[0.6, TAKEN_LINES[min(k, 3) - 1], 6.0]]
        if k < 3:
            g.say(f"A soul flame  ({k} / 3)", 3.0)
            self.queue.append([0.5, self.riddle_text(), 11.0])
        else:
            g.say("The last soul is yours. Somewhere ahead, a gate groans open...", 5.0)
            g.world.gate_unlocked = True
            g.sound("gate", 0.6)

    # kept so older callers (the self-test) still work
    break_seal = take

    def flame_pos(self, n):
        return self.pos[n] + glm.vec3(0, 0.05 * math.sin(self.game.time * 2.0 + len(n)), 0)

    # ---- drawing -------------------------------------------------------------------
    def draw(self):
        g = self.game
        t = g.time
        for n in self.names:
            if n in self.broken:
                continue
            f = self.flame_pos(n)
            fl = 1.0 + 0.12 * math.sin(t * 17 + len(n))
            g.draw(g.meshes["sphere"], glm.scale(T(f.x, f.y, f.z), glm.vec3(0.18, 0.38 * fl, 0.18)),
                   "white", (0, 0, 0), (1.1, 1.6, 2.4))
