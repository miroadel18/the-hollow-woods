"""mere.py - Chapter II, THE FROZEN MERE.

The marsh at the foot of the castle mountain froze the night Lady Elinor drowned.
Three SEALS chain the greater spirit to this place; each one holds a stolen soul
flame.  The spirit cannot say where they are: it was bound with riddles, so it
speaks only in riddles.  Every riddle is TRUE and points to one landmark.

    SITES   the seven landmarks (where they stand, their map symbol, their riddle)
    build_sites(world)   builds them (procedural geometry + a few imported models)
    Seals   the game side: which three landmarks hide a seal, the spirit's lines,
            "hold E to break the seal", and drawing the seals.
"""
import math

import glm

import meshes as M

IDENTITY = glm.mat4(1.0)
UP = glm.vec3(0, 1, 0)

# name: (x, z as a fraction of the map's half size, clear radius, map symbol, riddle)
SITES = {
    "boat": ((-0.55, -0.45), 9.0, "boat",
             "It bore the living o'er the water and ne'er returned for them. "
             "Now doth the ice hold it fast, as a fist. Seek thou where naught shall ever sail again."),
    "bell": ((0.55, -0.55), 8.0, "bell",
             "It hath a tongue yet no mouth. It called the village unto prayer... and then unto the water. "
             "Find the voice that hangeth and singeth not."),
    "lady": ((-0.6, 0.15), 8.0, "statues",
             "She standeth where she was lost, weeping tears of stone that never fall. "
             "Kneel thou before the one who sought to set me free."),
    "pier": ((0.6, 0.05), 9.0, "pier",
             "A road of bones, fashioned of wood. It walketh into the water, and there it endeth. "
             "Go thou where the road gave up."),
    "oak": ((0.05, -0.2), 9.0, "oak",
             "Eldest of all my children. They hung lanterns from its arms, that the dead might find their way. "
             "'Tis the tallest thing here that is not stone."),
    "stones": ((-0.35, 0.6), 9.0, "stones",
               "Seven stand in a ring and speak not; their names were buried with them. "
               "Stand thou in the midst of the silent."),
    "tower": ((0.45, 0.6), 10.0, "watchtower",
              "The maid kept watch for her father from on high, each night, until she watched no more. "
              "Find the stair that leadeth to an empty window."),
}

INTRO_LINES = [
    "Now mayst thou answer me, and I shall hear thee. We are bound, thou and I.",
    "Three seals bind me to this frozen place, and each doth hold a soul that was stolen.",
    "I may not tell thee where they lie. In riddles was I bound, and in riddles alone may I speak.",
]
BROKEN_LINES = [
    "One chain falleth... I remember the sky.",
    "Two. My roots reach the castle once more. Make haste - they feel it also.",
    "The last chain is broken. The gate standeth open. Come thou to the castle. Come unto me.",
]


def T(x, y, z, m=IDENTITY):
    return glm.translate(m, glm.vec3(x, y, z))


# ======================================================================
# building the landmarks (called by World._build_landmarks)
# ======================================================================
def build_sites(w):
    """Build every landmark; remember where each one's seal would lie (w.seal_spots)."""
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
    """A rowboat frozen half into the ice, tipped on its side, one oar snapped."""
    rng = w.rng
    yaw = float(rng.uniform(0, 6.28))
    base = glm.rotate(T(c.x, _gy(w, c.x, c.z) - 0.25, c.z), yaw, UP)
    base = glm.rotate(base, 0.32, glm.vec3(0, 0, 1))                 # rolled over a little
    L = 4.2
    w.add("old_wood", M.transform(M.box(1.0, 0.1, L * 0.9, uv_scale=0.5), T(0, 0.05, 0, base)))   # bottom
    for side in (-1, 1):
        for k, (h, tilt) in enumerate(((0.32, 0.35), (0.66, 0.5))):  # two planks per side, flaring out
            m = glm.rotate(T(side * (0.55 + 0.1 * k), h, 0, base), side * tilt, glm.vec3(0, 0, 1))
            w.add("old_wood", M.transform(M.box(0.08, 0.36, L * (0.95 - 0.08 * k), uv_scale=0.5), m))
        for end in (-1, 1):                                          # the hull closes towards bow and stern
            m = glm.rotate(T(side * 0.32, 0.45, end * L * 0.5, base), side * end * 0.6, UP)
            w.add("old_wood", M.transform(M.box(0.08, 0.7, 0.9, uv_scale=0.5), m))
    for z in (-0.9, 0.5):                                            # seats
        w.add("old_wood", M.transform(M.box(1.1, 0.07, 0.3, uv_scale=0.5), T(0, 0.55, z, base)))
    oar = glm.rotate(T(1.6, 0.1, -0.6, base), 0.4, UP)
    w.add("old_wood", M.transform(M.cylinder(0.04, 0.04, 2.2, 6), glm.rotate(oar, math.pi / 2, glm.vec3(1, 0, 0))))
    for k in range(-2, 3):
        q = glm.vec3(base * glm.vec4(0, 0, k * L / 5, 1))
        w.circles.append((q.x, q.z, 0.75))
    side = glm.vec3(base * glm.vec4(2.0, 0, 0.6, 1))
    return glm.vec3(side.x, 0, side.z)


def _bell(w, c):
    """A village bell in a wooden frame with a little roof - it hangs still, no rope left."""
    a = math.atan2(-c.x, -c.z)
    base = glm.rotate(T(c.x, _gy(w, c.x, c.z) - 0.1, c.z), a, UP)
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
    w.add("iron", M.transform(M.cylinder(0.62, 0.3, 1.05, 18), T(0, 3.05, 0, base)))   # the bell
    w.add("iron", M.transform(M.sphere(0.32, 12, 8), T(0, 4.05, 0, base)))
    w.add("iron", M.transform(M.sphere(0.12, 8, 6), T(0, 3.05, 0, base)))              # its tongue
    front = glm.vec3(base * glm.vec4(0, 0, 2.6, 1))                  # on the ground in front of the frame
    return glm.vec3(front.x, 0, front.z)


def _lady(w, c):
    """Lady Elinor's statue on a plinth at the edge of the ice, candle stubs at her feet."""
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
    front = c + to_path * 2.6
    return glm.vec3(front.x, 0, front.z)


def _pier(w, c):
    """A wooden pier walking out onto the ice; it breaks off halfway."""
    rng = w.rng
    out = -_toward_path(c)                                           # away from the path, onto the mere
    yaw = math.atan2(out.x, out.z)
    side = glm.vec3(out.z, 0, -out.x)
    top = _gy(w, c.x, c.z) + 0.75
    n = 9
    for k in range(n):
        q = c + out * (k * 1.1 - 4.0)
        if k >= 7 or (k == 5 and rng.random() < 0.7):
            continue                                                  # gone
        sag = 0.0 if k < 5 else -0.18 * (k - 4)
        m = glm.rotate(T(q.x, top + sag, q.z), yaw, UP)
        m = glm.rotate(m, float(rng.uniform(-0.04, 0.04)) + (0.12 if k == 6 else 0.0), glm.vec3(0, 0, 1))
        w.add("old_wood", M.transform(M.box(2.2, 0.1, 1.0, uv_scale=0.5), m))
        if k % 2 == 0:
            for sx in (-1, 1):
                p = q + side * sx * 1.05
                g = w.ground(p.x, p.z)
                w.add("old_wood", M.transform(M.cylinder(0.11, 0.1, top - g + 0.5, 7), T(p.x, g - 0.1, p.z)))
                w.circles.append((p.x, p.z, 0.25))
    end = c + out * 6.5
    return glm.vec3(end.x, 0, end.z)


def _oak(w, c):
    """The oldest tree: a huge dead oak with empty lantern cages hanging on chains."""
    rng = w.rng
    r = w._bare_tree(c.x, c.z, 17.0)
    w.circles.append((c.x, c.z, r + 0.2))
    w.tree_circles.add((c.x, c.z, r + 0.2))
    y = w.ground(c.x, c.z)
    for k in range(5):
        a = k * 1.3 + 0.4
        d = float(rng.uniform(2.2, 3.6))
        p = glm.vec3(c.x + math.cos(a) * d, y + float(rng.uniform(4.2, 5.6)), c.z + math.sin(a) * d)
        drop = float(rng.uniform(0.8, 1.8))
        w.add("iron", M.segment(p, p - glm.vec3(0, drop, 0), 0.015, 0.015, 4))
        q = p - glm.vec3(0, drop + 0.25, 0)
        for sx, sz in ((-1, -1), (-1, 1), (1, -1), (1, 1)):          # an empty cage
            w.add("iron", M.transform(M.box(0.03, 0.42, 0.03), T(q.x + sx * 0.13, q.y, q.z + sz * 0.13)))
        for dy in (-0.21, 0.21):
            w.add("iron", M.transform(M.box(0.3, 0.03, 0.3), T(q.x, q.y + dy, q.z)))
    to_path = _toward_path(c)
    root = c + to_path * (r + 1.4)
    return glm.vec3(root.x, 0, root.z)


def _stones(w, c):
    """Seven standing stones in a ring, leaning, with a flat stone in the middle."""
    rng = w.rng
    for k in range(7):
        a = k * 2 * math.pi / 7 + 0.2
        q = c + glm.vec3(math.cos(a), 0, math.sin(a)) * 5.0
        h = float(rng.uniform(2.4, 3.6))
        m = glm.rotate(T(q.x, _gy(w, q.x, q.z) - 0.3, q.z), -a, UP)
        m = glm.rotate(m, float(rng.uniform(-0.12, 0.12)), glm.vec3(0, 0, 1))
        w.add("stone", M.transform(M.box(1.0, h, 0.6, uv_scale=0.5), T(0, h / 2, 0, m)))
        w.circles.append((q.x, q.z, 0.7))
    return glm.vec3(c.x, 0, c.z)


def _tower(w, c):
    """Wren's tower: a tall gothic tower, its stair broken, an empty window at the top."""
    to_path = _toward_path(c)
    yaw = math.atan2(to_path.x, to_path.z)
    w.place_model("gothic_tower_game", c.x, c.z, height=15.0, yaw=yaw, sink=0.2, tint=(0.7, 0.7, 0.75))
    w._rubble(c, 6.5, 12)
    door = c + to_path * 4.2
    return glm.vec3(door.x, 0, door.z)


BUILDERS = {"boat": _boat, "bell": _bell, "lady": _lady, "pier": _pier, "oak": _oak,
            "stones": _stones, "tower": _tower}


# ======================================================================
# the game side
# ======================================================================
class Seals:
    BREAK_TIME = 2.2            # seconds of holding E
    REACH = 2.6                 # how close you must be

    def __init__(self, game):
        self.game = game
        w = game.world
        names = list(SITES)
        self.names = [str(n) for n in game.rng.choice(names, 3, replace=False)]   # random each game
        self.pos = {}
        for n in self.names:
            s = w.seal_spots[n]
            self.pos[n] = glm.vec3(s.x, w.walk_height(s.x, s.z), s.z)
        self.broken = set()
        self.hold = 0.0
        self.near = None
        self.queue = []                       # the spirit's lines: [seconds to wait, text, seconds shown]
        t = 2.5
        for line in INTRO_LINES:
            self.queue.append([t, line, 6.0])
            t = 0.4
        self.queue.append([0.4, self.riddle_text(), 11.0])

    # ---- what the spirit says ----------------------------------------------
    def target(self):
        """The seal the spirit's riddle points to: the first one not broken yet."""
        for n in self.names:
            if n not in self.broken:
                return n
        return None

    def riddle_text(self):
        n = self.target()
        return SITES[n][3] if n else BROKEN_LINES[-1]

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
    def update(self, dt, holding_e):
        g = self.game
        self._speak(dt)
        p = g.player.pos
        self.near = None
        for n in self.names:
            if n in self.broken:
                continue
            q = self.pos[n]
            if math.hypot(q.x - p.x, q.z - p.z) < self.REACH:
                self.near = n
            if g.rng.random() < dt * 30:                              # the chained soul flame flickers
                g.particles.emit(self.flame_pos(n), 1, (0.06, 0.04, 0.06), (0, 0.9, 0), (0.15, 0.3, 0.15),
                                 (0.5, 0.75, 1.0, 0.9), 0.7, 0.16)
        if self.near is not None and holding_e:
            if self.hold == 0.0:
                self._wake_harvester()
                g.sound("whisper", 0.8)
            self.hold += dt
            q = self.pos[self.near]
            if g.rng.random() < dt * 40:                              # cracks of light from the runes
                g.particles.emit(q + glm.vec3(0, 0.15, 0), 2, (0.9, 0.05, 0.9), (0, 1.2, 0), (0.6, 0.6, 0.6),
                                 (0.55, 0.8, 1.0, 0.9), 0.6, 0.05)
            g.camera.shake = max(getattr(g.camera, "shake", 0.0), 0.15 * self.hold)
            if self.hold >= self.BREAK_TIME:
                self.break_seal(self.near)
        else:
            self.hold = max(0.0, self.hold - dt * 2.0)

    def _wake_harvester(self):
        """Breaking a seal is loud: a Harvester comes for you."""
        for c in self.game.creatures:
            if c.active and not getattr(c, "from_fog", False) and getattr(c, "mode", "hidden") == "hidden":
                c.timer = min(getattr(c, "timer", 1.0), 1.2)
                break

    def break_seal(self, n):
        g = self.game
        self.broken.add(n)
        self.hold = 0.0
        q = self.pos[n]
        g.particles.emit(self.flame_pos(n), 90, (0.2, 0.2, 0.2), (0, 1.0, 0), (2.2, 2.0, 2.2),
                         (0.55, 0.8, 1.0, 1.0), 1.6, 0.08)
        g.particles.emit(q + glm.vec3(0, 0.2, 0), 50, (1.0, 0.05, 1.0), (0, 0.4, 0), (2.5, 0.6, 2.5),
                         (0.7, 0.85, 1.0, 0.7), 1.2, 0.12, additive=False)
        g.sound("hit", 0.7)
        g.sound("chime", 0.9)
        g.camera.shake = 1.0
        g.flames_taken += 1
        k = len(self.broken)
        g.caption = None
        self.queue = [[0.6, BROKEN_LINES[min(k, 3) - 1], 6.0]]
        if k < 3:
            g.say(f"A seal breaks  ({k} / 3)", 3.0)
            self.queue.append([0.5, self.riddle_text(), 11.0])
        else:
            g.say("The last seal breaks. Somewhere ahead, a gate groans open...", 5.0)
            g.world.gate_unlocked = True
            g.sound("gate", 0.6)

    def flame_pos(self, n):
        return self.pos[n] + glm.vec3(0, 1.35 + 0.06 * math.sin(self.game.time * 2.0 + len(n)), 0)

    # ---- drawing -------------------------------------------------------------------
    def draw(self):
        """A seal: a dark stone disc with a ring of glowing runes, four short posts, and
        iron chains from the posts to a soul flame held in the air above it."""
        g = self.game
        t = g.time
        for n in self.names:
            q = self.pos[n]
            whole = n not in self.broken
            pulse = (0.75 + 0.25 * math.sin(t * 2.2 + len(n))) if whole else 0.0
            if whole and self.near == n:
                pulse += 0.6 * self.hold / self.BREAK_TIME
            g.draw(g.meshes["cyl"], glm.scale(T(q.x, q.y - 0.05, q.z), glm.vec3(2.4, 0.16, 2.4)), "stone",
                   (0.32, 0.32, 0.36))
            for k in range(12):                                       # the runes
                a = k * math.pi / 6
                m = glm.rotate(T(q.x + math.cos(a) * 0.85, q.y + 0.12, q.z + math.sin(a) * 0.85), -a, UP)
                g.draw(g.meshes["box"], glm.scale(m, glm.vec3(0.08, 0.03, 0.22 if k % 2 else 0.12)), "white",
                       (0.05, 0.05, 0.06), (0.5 * pulse, 0.9 * pulse, 1.6 * pulse))
            f = self.flame_pos(n)
            for k in range(4):
                a = k * math.pi / 2 + math.pi / 4
                b = glm.vec3(q.x + math.cos(a) * 1.25, q.y, q.z + math.sin(a) * 1.25)
                g.draw(g.meshes["box"], glm.scale(T(b.x, b.y + 0.5, b.z), glm.vec3(0.2, 1.0, 0.2)), "stone",
                       (0.4, 0.4, 0.44))
                if whole:                                             # a taut chain to the flame
                    self._rod(b + glm.vec3(0, 0.95, 0), f, 0.025)
                else:                                                 # snapped: a short end hangs down
                    self._rod(b + glm.vec3(0, 0.95, 0), b + glm.vec3(0, 0.45, 0), 0.025)
            if whole:
                fl = 1.0 + 0.12 * math.sin(t * 17 + len(n))
                g.draw(g.meshes["sphere"], glm.scale(T(f.x, f.y, f.z), glm.vec3(0.24, 0.48 * fl, 0.24)),
                       "white", (0, 0, 0), (1.1, 1.6, 2.4))

    def _rod(self, a, b, r):
        """Draw the unit cylinder (y from 0 to 1) stretched from point a to point b."""
        g = self.game
        d = b - a
        length = glm.length(d)
        if length < 1e-4:
            return
        d /= length
        axis = glm.cross(UP, d)
        m = T(a.x, a.y, a.z)
        if glm.length(axis) > 1e-5:
            m = glm.rotate(m, math.acos(max(-1.0, min(1.0, d.y))), glm.normalize(axis))
        g.draw(g.meshes["cyl"], glm.scale(m, glm.vec3(r * 2, length, r * 2)), "metal", (0.3, 0.3, 0.33),
               spec=0.6, shininess=40)
