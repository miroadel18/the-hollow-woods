"""keep.py - Chapter III, BLACKMERE KEEP: the inside of the castle.

THE BUILDING is drawn as a text MAP: one character = one 4 x 4 m cell.
    #  solid rock       g gate hall      c corridor       t Edric's throne hall
    k  side corridor    d the dungeon    u tunnels        h the HEART (the spirit)
The builder walks the map and snaps the pieces of a modular kit (Sketchfab "Medieval
Underground Dungeon", split by tools/blender/kit_pieces.py) onto the grid:
  - a FLOOR tile on every cell (dirt in the tunnels)
  - a WALL on every edge between a floor cell and rock.  Each wall piece rises and
    curves over: two facing walls 4 m apart close into a VAULTED brick tunnel
  - a CORNER piece where two walls meet (it fills the vault's corner)
  - a DOORWAY (an arch) on every edge between two different rooms
  - a dark ceiling slab over everything, so no sky shows through big rooms
All copies of one piece are merged into ONE mesh per material (World._finish), so the
whole keep is drawn in a handful of draw calls; the same geometry, cut into map tiles,
casts the LANTERN SHADOWS.

THE STORY (KeepGame): the greater spirit's riddles lead to two soul flames - Lady
Elinor's on her tomb in the throne hall, and her daughter Wren's in the dungeon.  Taking
both lifts the iron bars before the heart.  At the heart the spirit tells the wraith who
it really is, asks one last riddle, and the wraith chooses how the story ends.
"""
import math
import os

import glm
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFilter

import meshes as M
import models
from glutils import texture_from_image
from world import World, Item, T, UP

KIT_H = 4.86             # the kit's own wall height (the vault's top) ...
KIT_IN = 0.9             # ... and how far a wall piece's base is from its centre
S = 2.0                  # BLACKMERE IS A CASTLE: every kit piece at TWICE its size
CELL = 4.0 * S           # 8 m cells
WALL_H = KIT_H * S       # 9.7 m vaults
WALL_IN = KIT_IN * S
DOOR_HALF = 1.2          # half the width you can pass through a doorway arch (3 m arches)
MARGIN = 0.55            # how close to a wall's foot you can float

#  y the courtyard BEFORE THE GATE (outside)      v the gate passage
#  p THE GREAT HALL (a scanned model: Sponza)    s THE GRAND STAIR (scanned: Margam Castle)
#  k gallery    d the dungeon    u the way down    h THE HEART   (underground: the dungeon kit)
BIG = "psvy"             # rooms NOT built from the dungeon kit (they pass only through DOORS, below)
MAP = [
    "###################",
    "#hhh###############",
    "#hhh###############",
    "#hhh###############",
    "##u################",
    "##u######dd########",
    "##uuuuuuudd########",
    "##########k########",
    "##########k########",
    "ssssssppppk########",
    "ssssssppppk########",
    "sssssspppp#########",
    "sssssspppp#########",
    "sssssspppp#########",
    "######pppp#########",
    "######pppp#########",
    "######pppp#########",
    "#######vv##########",
    "#######vv##########",
    "#####yyyyyy########",
    "#####yyyyyy########",
    "#####yyyyyy########",
    "###################",
]
ROOM_NAMES = {"y": "before the gate", "v": "the gate passage", "p": "the great hall", "s": "the grand stair", "c": "the corridor", "t": "the great hall", "b": "the banquet hall",
              "a": "an archway", "e": "Elinor's chapel", "k": "the gallery", "d": "the dungeon",
              "u": "the way down", "h": "the heart"}
HEART_DOOR = ((4, 2), (3, 2))           # the doorway into the heart: barred until both flames are taken

# ---- the greater spirit's lines (old English: it is very old) ------------------------
INTRO_LINES = [
    "Thou standest at the gate of Blackmere. Enter. I feel thee near, as a root feeleth the rain.",
    "Two souls are held in this house, and thou must bear them to me ere the way below will open.",
]
RIDDLES = {
    "elinor": "She who sought to free me sleepeth in stone, where the lord may look upon her from his high seat. "
              "Her light lieth upon her breast.",
    "wren": "The child watched from the tower, and they put her down below, behind iron, in the dark. "
            "Go down to where the bars are.",
}
TAKEN_LINES = {
    "elinor": "Elinor... I know this light. She wept for me, once.",
    "wren": "Wren. Little bird. Thou art free of the iron now.",
}
OPEN_LINE = "Both are with thee. The iron below is lifted. Come down through the dark, and come to me."
FINALE_LINES = [
    "So. Thou art come at last, little lantern.",
    "Look upon the portrait in the hall above. The lantern in his hand - is it not thine own?",
    "Thou art Edric Vane, lord of Blackmere. Thou didst chain me here, and drink the souls of thine own people.",
    "Dying, I spent the last of my strength to unmake thee, and bound thee to me, that thou mightst undo what thou hast done.",
    "Now answer me this, the last riddle: what didst thou take from all of them, that thou must give back, "
    "though it be the last thing thou hast?",
]
CHOICE_TEXT = "1   Break the last chain - give back what you took, and fade\n2   Take the spirit's power - and rule Blackmere again"
ENDINGS = {
    1: ("THE LANTERN GOES OUT",
        "You lay your lantern on the altar, and break the last chain.\n\n"
        "The roots drink the light. The souls you carried rise, one by one, into the dark above "
        "the keep - and the fog over the Hollow Woods begins, at last, to lift.\n\n"
        "When morning comes there is no one in the heart of Blackmere. Only a cold lantern, "
        "and a new green shoot breaking through the stone."),
    2: ("THE LORD RETURNS",
        "You close your hand around the chains, and the spirit's light pours into you.\n\n"
        "The roots wither. The fog thickens. Somewhere above, the Harvesters turn their empty "
        "hoods towards the throne hall, and kneel.\n\n"
        "Lord Edric Vane sits upon his throne once more. He will not die. He will never die.\n\n"
        "And the Hollow Woods will never be quiet again."),
}


# ======================================================================
def add_kit(world, name, matrix, minimap=True, tint=(0.85, 0.8, 0.76)):
    """Add a copy of kit piece 'name' (assets/kit/<name>) to a world's merged scenery:
    one material per part of the piece, registered on first use."""
    if "MATERIALS" not in world.__dict__:
        world.MATERIALS = dict(type(world).MATERIALS)       # never change the shared class table
    model = models.get("kit/" + name, world.tex["white"], keep_origin=True)
    for k, (mesh, mat) in enumerate(model.parts):
        key = f"kit_{name}_{k}"
        if key not in world.MATERIALS:
            world.tex[key] = mat.albedo
            world.MATERIALS[key] = (key, tint, 0.12, 16, {} if minimap else {"on_minimap": False})
    for k, (v, i) in enumerate(model.geometry):
        world.add(f"kit_{name}_{k}", M.transform((v, i), matrix))


def yaw_for(u):
    """Yaw that turns a kit piece's local +x towards direction u (x, z)."""
    return math.atan2(-u[1], u[0])


# ======================================================================
class BigRoom:
    """One scanned/modelled ROOM placed whole (Sponza, the Margam stair): its model, and the
    table of where you can stand in it (tools/blender/bake_floors.py), turned and scaled
    the same way.  doors = boxes (x0, x1, z0, z1, floor height) where its walls were cut
    open in Blender: there the floor is given, so you can walk through the opening."""

    def __init__(self, world, name, centre, yaw, scale, y0, tint, half, doors):
        self.c, self.a, self.s, self.y0, self.half, self.doors = centre, yaw, scale, y0, half, doors
        world._prop(name, glm.vec3(centre.x, y0, centre.z), yaw, scale, tint)
        d = np.load(os.path.join(models.ASSETS, name, "floors.npz"))
        self.F, self.x0, self.step = d["floors"], float(d["x0"]), float(d["step"])
        self.W = d["walls"] if "walls" in d.files else np.zeros(self.F.shape, np.uint8)

    def inside(self, x, z):
        return abs(x - self.c.x) <= self.half[0] and abs(z - self.c.z) <= self.half[1]

    def point(self, bx, by, y=None):
        """Model (Blender) coordinates -> the game.  y=None: on the floor there."""
        lx, lz = bx * self.s, -by * self.s
        ca, sa = math.cos(self.a), math.sin(self.a)
        q = glm.vec3(self.c.x + lx * ca + lz * sa, 0.0, self.c.z - lx * sa + lz * ca)
        q.y = self.floor_at(q.x, q.z, 99.0) if y is None else y
        return q

    def _ij(self, x, z):
        dx, dz = x - self.c.x, z - self.c.z
        ca, sa = math.cos(self.a), math.sin(self.a)
        lx, lz = dx * ca - dz * sa, dx * sa + dz * ca
        return int(round((lx / self.s - self.x0) / self.step)), int(round((-lz / self.s - self.x0) / self.step))

    def in_door(self, x, z):
        return any(x0 <= x <= x1 and z0 <= z <= z1 for x0, x1, z0, z1, f in self.doors)

    def wall_between(self, a, b):
        """Is there a (thin) wall between the floor columns of a and b, at a's height?"""
        if self.in_door(a.x, a.z) or self.in_door(b.x, b.z):
            return False
        (i, j), (i1, j1) = self._ij(a.x, a.z), self._ij(b.x, b.z)
        n = self.F.shape[0]
        for _ in range(8):
            if (i, j) == (i1, j1) or not (0 <= i < n and 0 <= j < n):
                return False
            col = self.F[i, j]
            k = int(np.nanargmin(np.abs(col * self.s + self.y0 - a.y))) if np.any(col == col) else 0
            m = int(self.W[i, j, k])
            if i != i1:
                bit, i = (1, i + 1) if i1 > i else (2, i - 1)
            else:
                bit, j = (4, j + 1) if j1 > j else (8, j - 1)
            if m & bit:
                return True
        return False

    def floors(self, x, z):
        for x0, x1, z0, z1, f in self.doors:
            if x0 <= x <= x1 and z0 <= z <= z1:
                return [f]
        dx, dz = x - self.c.x, z - self.c.z
        ca, sa = math.cos(self.a), math.sin(self.a)
        lx, lz = dx * ca - dz * sa, dx * sa + dz * ca
        i = int(round((lx / self.s - self.x0) / self.step))
        j = int(round((-lz / self.s - self.x0) / self.step))
        n = self.F.shape[0]
        if not (0 <= i < n and 0 <= j < n):
            return []
        return [float(f) * self.s + self.y0 for f in self.F[i, j] if f == f]

    def floor_at(self, x, z, y):
        fl = self.floors(x, z)
        below = [f for f in fl if f <= y + 0.6]
        return max(below) if below else (min(fl) if fl else 0.0)


class AutoDoor:
    """A door that OPENS BY ITSELF when the wraith comes near and swings shut again after.
    leaves = [(prop, hinge, yaw, sign, scale)]: each leaf turns on its hinge by sign*angle.
    While it is mostly shut, the line a-b (where it stands closed) cannot be crossed."""
    SWING = 1.45

    def __init__(self, leaves, a, b, reach=4.5, cond=None):
        self.leaves, self.a, self.b, self.reach = leaves, glm.vec3(a.x, 0, a.z), glm.vec3(b.x, 0, b.z), reach
        self.cond = cond                                          # None, or cond() says if it may open
        self.centre = (self.a + self.b) * 0.5
        self.t = 0.0
        self.place()

    def place(self):
        th = self.SWING * (1.0 - (1.0 - self.t) ** 2)            # (eases open)
        for prop, h, yaw, sign, sc in self.leaves:
            prop.matrix = glm.scale(glm.rotate(T(h.x, h.y, h.z), yaw + sign * th, UP), glm.vec3(sc))

    def blocks(self, p, r=0.3):
        if self.t > 0.55:
            return False
        ab, ap = self.b - self.a, glm.vec3(p.x, 0, p.z) - self.a
        u = max(0.0, min(1.0, glm.dot(ap, ab) / max(1e-6, glm.dot(ab, ab))))
        return glm.length(ap - ab * u) < r + 0.12

    def stops(self, old, new):
        """May not move from old to new: into the shut door, or across its line."""
        if self.t > 0.55:
            return False
        if self.blocks(new) and not self.blocks(old):
            return True
        ab = self.b - self.a
        s0 = ab.x * (old.z - self.a.z) - ab.z * (old.x - self.a.x)
        s1 = ab.x * (new.z - self.a.z) - ab.z * (new.x - self.a.x)
        if s0 * s1 >= 0:
            return False
        q = old + (new - old) * (s0 / (s0 - s1))
        u = glm.dot(glm.vec3(q.x, 0, q.z) - self.a, ab) / max(1e-6, glm.dot(ab, ab))
        return -0.1 <= u <= 1.1


class KeepWorld(World):
    MATERIALS = dict(World.MATERIALS)
    MATERIALS["hall_wall"] = ("hall_wall", (0.42, 0.4, 0.38), 0.08, 12, {})       # Sponza's own stone
    MATERIALS["hall_floor"] = ("hall_floor", (0.45, 0.43, 0.41), 0.15, 20, {})
    MATERIALS["velvet"] = ("wool", (0.2, 0.022, 0.02), 0.05, 6, {"on_minimap": False})   # the lord's red runner
    MATERIALS["ceiling"] = ("bricks", (0.25, 0.23, 0.22), 0.05, 8, {"on_minimap": False})

    def __init__(self, cfg, textures):
        self.cfg, self.tex = cfg, dict(textures)
        for name, f in (("hall_wall", "brickwall_01_baseColor"), ("hall_floor", "floor_01_baseColor")):
            for ext in (".jpg", ".png"):
                path = os.path.join(models.ASSETS, "k_sponza", "textures", f + ext)
                if os.path.exists(path):
                    self.tex[name] = texture_from_image(Image.open(path).convert("RGB"))
                    break
            else:
                self.tex[name] = self.tex["bricks"]
        self.MATERIALS = dict(KeepWorld.MATERIALS)
        self.L = cfg["half_size"]
        self.amp = 0.0
        self.water_level = None
        self.rng = np.random.default_rng(cfg["seed"])
        self.extent = 200
        self.circles, self.boxes, self.canopies, self.clear, self.flat_spots = [], [], [], [], []
        self.tree_circles = set()
        self.items, self.point_lights, self.batches, self.shadow_chunks = [], [], [], []
        self.backdrop, self.props, self.grave_spots, self.fires, self.sticks = [], [], [], [], []
        self.parts, self.corner_spots, self.landmark_spots = {}, {}, {}
        self.gate_open, self.gate_unlocked = 0.0, False
        self.door_box = (0.0, 0.0, 0.0, 0.0)                  # (outdoor gate; here the bars are in collide)
        self.water, self.cabin = None, None
        self.castle_center = glm.vec3(0, -900, 0)           # (no castle backdrop: we are inside it)
        self.torches = []                                   # flame tips of the wall torches
        self.ghosts_pass = True                             # Harvesters drift THROUGH the walls here
        self.rows, self.cols = len(MAP), len(MAP[0])
        self.L = max(self.rows, self.cols) * CELL / 2 + 10.0      # (the outdoor map border: past the castle)
        self.cells = {(r, c): ch for r, row in enumerate(MAP) for c, ch in enumerate(row) if ch != "#"}
        self.big = []                                       # BigRoom: Sponza, the stair
        self.special = {}                                   # doorways into the big rooms (see _door)
        self.gate_x = (self.centre(18, 7).x + self.centre(18, 8).x) / 2
        self.gate_z = self.centre(18, 7).z - CELL / 2       # the castle's outer wall face
        self.spawn = glm.vec3(self.gate_x, 0.0, self.centre(21, 7).z)
        self.gdoor, self.inside, self.castle_prop, self.door_props = 0.0, False, None, []
        self.autodoors = []                                 # doors that open by themselves (AutoDoor)
        a, b = HEART_DOOR
        self.gate = (self.centre(*a) + self.centre(*b)) * 0.5      # the barred doorway into the heart
        self._plan_doors()
        self._build_shell()
        self._build_rooms()
        self._finish()

    # ---- the grid -------------------------------------------------------------
    def centre(self, r, c):
        return glm.vec3((c - self.cols / 2 + 0.5) * CELL, 0.0, (self.rows / 2 - r - 0.5) * CELL)

    def cell_of(self, x, z):
        c = int(math.floor(x / CELL + self.cols / 2))
        r = int(math.floor(self.rows / 2 - z / CELL))
        return r, c

    def room_at(self, x, z):
        return self.cells.get(self.cell_of(x, z))

    # ---- placing kit pieces ---------------------------------------------------
    def _piece(self, name, matrix, minimap=True):
        add_kit(self, name, matrix, minimap)

    @staticmethod
    def _yaw_for(u):
        """Yaw that turns a piece's local +x towards direction u (x, z)."""
        return math.atan2(-u[1], u[0])

    def _build_shell(self):
        """Floors, walls, doorways, corners and the ceiling, from MAP - every kit piece
        scaled S times (a castle, not a cellar)."""
        dirs = [(-1, 0, (0, 1)), (1, 0, (0, -1)), (0, -1, (-1, 0)), (0, 1, (1, 0))]   # (dr, dc, n=(x, z))
        big = glm.vec3(S)
        done = set()
        for (r, c), room in self.cells.items():
            if room in BIG:                       # the big rooms are whole models (no kit pieces)
                continue
            p = self.centre(r, c)
            floor = "dirt" if room == "u" else "floor"
            self._piece(floor, glm.scale(T(p.x, (-0.14 if floor == "floor" else -0.08) * S, p.z), big))
            self.add("ceiling", M.transform(M.box(CELL + 0.2, 0.5, CELL + 0.2, uv_scale=0.25),
                                            T(p.x, WALL_H + 0.3, p.z)))
            walls = {}
            for dr, dc, n in dirs:
                other = self.cells.get((r + dr, c + dc))
                e = p + glm.vec3(n[0], 0, n[1]) * (CELL / 2)
                o = e - glm.vec3(n[0], 0, n[1]) * WALL_IN
                if other is not None and other in BIG and frozenset(((r, c), (r + dr, c + dc))) not in self.special:
                    other = None                                          # a big room's side: a wall
                if other is None:                                         # rock: a wall
                    walls[n] = True
                    m = glm.rotate(T(o.x, 0, o.z), yaw_for(n), UP)
                    self._piece("wall", glm.scale(m, big), minimap=False)
                elif other != room:                                       # another room: a doorway
                    key = frozenset(((r, c), (r + dr, c + dc)))
                    if key in done:
                        continue
                    done.add(key)
                    m = glm.rotate(T(o.x, 0, o.z), yaw_for((-n[0], -n[1])), UP)
                    self._piece("doorway", glm.scale(m, big), minimap=False)
            # CORNERS: where two walls of this cell meet, fill the vault's corner
            for nx in (-1, 1):
                for nz in (-1, 1):
                    if walls.get((nx, 0)) and walls.get((0, nz)):
                        corner = p + glm.vec3(nx, 0, nz) * (CELL / 2)
                        u = (-nx, -nz)                                     # towards the cell's middle
                        for k in range(4):
                            yaw = k * math.pi / 2
                            cx = math.cos(yaw) + math.sin(yaw)             # where local (1, 0, 1) goes
                            cz = -math.sin(yaw) + math.cos(yaw)
                            if cx * u[0] > 0 and cz * u[1] > 0:
                                break
                        m = glm.rotate(glm.mat4(1.0), yaw, UP)
                        pillar = glm.vec3(m * glm.vec4(-0.95 * S, 0, -0.95 * S, 1))   # the corner's pillar
                        o = corner - pillar
                        self._piece("corner", glm.scale(glm.translate(glm.mat4(1.0), o) * m, big), minimap=False)

    # ---- props ------------------------------------------------------------------
    def _prop(self, name, pos, yaw=0.0, scale=1.0, tint=(1, 1, 1), block=None):
        model = models.get(name, self.tex["white"], keep_origin=True)
        m = glm.scale(glm.rotate(T(pos.x, pos.y, pos.z), yaw, UP), glm.vec3(scale))
        centre = pos + glm.vec3(0, model.size.y * scale * 0.5, 0)
        self.props.append(models.Prop(model, m, scale, tint, 1.0, pos=centre, yaw=yaw))
        if block:
            self.circles.append((pos.x, pos.z, block))
        return m

    def _wall_torch(self, r, c, n, up=3.0):
        """A torch on the wall of cell (r, c) on side n (x, z) (n points at the wall)."""
        p = self.centre(r, c)
        e = p + glm.vec3(n[0], 0, n[1]) * (CELL / 2 - 0.62)          # (the kit's wall face)
        self._wall_torch_at(glm.vec3(e.x, up, e.z), n)

    def _bars(self, x0, x1, z, h, y0=0.0):
        """A row of iron bars from x0 to x1 (at z), from y0 up to h: rods, and a rail every 2 m."""
        n = max(2, int(round(abs(x1 - x0) / 0.24)))
        for i in range(n + 1):
            x = x0 + (x1 - x0) * i / n
            self.add("iron", M.segment(glm.vec3(x, y0, z), glm.vec3(x, h, z), 0.032, 0.032, 6))
        k = max(1, int(round((h - y0) / 2.0)))
        for j in range(k + 1):
            y = y0 + 0.12 + (h - y0 - 0.24) * j / k
            self.add("iron", M.segment(glm.vec3(x0, y, z), glm.vec3(x1, y, z), 0.05, 0.05, 6))

    def _web(self, pos, yaw, k=0, scale=1.6):
        self._prop(f"k_web{2 + k % 3}", pos, yaw, scale, tint=(0.7, 0.7, 0.72))

    def _pillar(self, x, z):
        """A great stone pillar from the floor to the vault: base, shaft, capital."""
        self.add("bricks", M.transform(M.box(2.3, 0.7, 2.3, uv_scale=0.35), T(x, 0.35, z)))
        self.add("stone", M.transform(M.cylinder(0.85, 0.75, WALL_H - 1.6, 16, uv_repeat=(3, 4)), T(x, 0.7, z)))
        self.add("bricks", M.transform(M.box(2.1, 0.7, 2.1, uv_scale=0.35), T(x, WALL_H - 0.6, z)))
        self.circles.append((x, z, 1.15))

    def _chandelier(self, at, scale=1.8):
        self._prop("k_chandelier", at, 0.0, scale, tint=(0.6, 0.55, 0.5))
        self.add("iron", M.segment(at + glm.vec3(0, 1.3 * scale, 0), glm.vec3(at.x, WALL_H + 0.1, at.z), 0.05, 0.05, 5))
        self.point_lights.append(("chandelier", at + glm.vec3(0, 0.6, 0)))

    def _build_rooms(self):
        rng = self.rng
        C = self.centre
        H2 = CELL / 2
        self._build_gate()
        self._build_great_hall()
        self._build_stair_hall()
        # ---- the gallery up to the dungeon -----------------------------------------------
        for r in (7, 8, 9, 10):
            self._wall_torch(r, 10, (1, 0))
        # ---- the dungeon: a cell behind bars, Wren in it ------------------------------------
        # (Miro, 9 Dec: no corridor and no wooden doors.  The model's corridor - its outer wall,
        # its ceiling and the arched doors at both ends - was cut away in Blender, and its barred
        # gate taken out as a model of its own, k_cells_gate.)  The bars run on from the cell to
        # the walls of the room on both sides; the gate opens as you come - once the mother's
        # flame is yours.
        dc = (C(5, 9) + C(6, 10)) * 0.5 + glm.vec3(0, 0, 1.5)
        k = 1.1
        self._prop("k_cells", glm.vec3(dc.x, -0.56 * k, dc.z), math.pi / 2, k, tint=(0.75, 0.72, 0.7))
        X = lambda by: dc.x - by * k                       # model (Blender) -> the game
        Z = lambda bx: dc.z - bx * k
        zf, back = Z(0.92), Z(-3.6)                        # the line of the bars; the cell's back wall
        xa, xb = X(4.3), X(-4.3)                           # the cell's two side walls
        room_w, room_e = C(5, 9).x - CELL / 2, C(5, 10).x + CELL / 2
        for x0, x1 in ((room_w, xa), (xb, room_e)):        # (Miro: right up into the vault)
            self._bars(x0, x1, zf, WALL_H + 0.6)
        self._bars(xa, xb, zf, WALL_H + 0.6, y0=(4.23 - 0.56) * k)          # and above the cell
        g0, g1 = X(3.85), X(1.2)                           # the gate
        walls = [(room_w, g0, zf - 0.15, zf + 0.15), (g1, room_e, zf - 0.15, zf + 0.15),
                 (xa - 0.25, xa + 0.25, zf, back), (xb - 0.25, xb + 0.25, zf, back),
                 (room_w, room_e, back - 0.2, C(5, 9).z + CELL / 2)]          # (behind the cell)
        self.boxes += walls
        # the camera must not slip through the bars or the cell's walls, nor up through its roof
        self.cam_boxes = [w_ + (9.0,) for w_ in walls[:4]] + [(xa, xb, zf, back, 1e9)]
        self.jail_roof = 3.7
        self.point_lights.append(("candle", glm.vec3(dc.x, 2.6, zf - 2.0)))     # a light before the bars
        self._prop("k_cells_gate", glm.vec3(g0, 0.0, zf), 0.0, k, tint=(0.75, 0.72, 0.7))
        leaf = (self.props[-1], glm.vec3(g0, 0.0, zf), math.pi / 2, -1.0, k)
        self.cell_gate = AutoDoor([leaf], glm.vec3(g0, 0, zf), glm.vec3(g1, 0, zf), reach=3.2)
        self.autodoors.append(self.cell_gate)
        self.wren = dc + glm.vec3(-2.6 * k, 0, 2.4 * k)
        self._wall_torch(5, 10, (1, 0))
        self._wall_torch(6, 10, (1, 0))
        # ---- the way down: coffins, cobwebs, the dark ----------------------------------------
        tunnel = sorted(k_ for k_, v in self.cells.items() if v == "u")
        for k_, (r, c) in enumerate(tunnel):
            p = C(r, c)
            if k_ % 3 == 1:
                self._prop("k_coffin", p + glm.vec3(rng.uniform(-2.0, 2.0), 0, rng.uniform(-2.0, 2.0)),
                           float(rng.uniform(0, 6.28)), 1.3, block=0.8)
            if k_ % 2 == 0:
                self._web(p + glm.vec3(rng.uniform(-2.5, 2.5), 6.0, rng.uniform(-2.5, 2.5)), float(rng.uniform(0, 6.28)), k_)
            if k_ % 3 == 0:
                n = [(nx, nz) for nx, nz, dr, dc_ in ((0, 1, -1, 0), (0, -1, 1, 0), (-1, 0, 0, -1), (1, 0, 0, 1))
                     if (r + dr, c + dc_) not in self.cells]
                if n:
                    self._wall_torch(r, c, n[0], up=2.6)
        # ---- the heart: the altar, braziers, the spirit's roots --------------------------------
        hc = C(2, 2)
        self.altar = hc
        self._prop("k_altar", hc, 0.0, 1.4, tint=(0.7, 0.7, 0.7), block=2.1)
        for sx in (-1, 1):
            for sz in (-1, 1):
                q = hc + glm.vec3(sx * 7.5, 0, sz * 7.5)
                self._prop("k_brazier", q, 0.0, 1.3, block=0.9)
                self.fires.append(q + glm.vec3(0, 1.45, 0))
                self.point_lights.append(("fire", q + glm.vec3(0, 2.0, 0)))
        # THE SPIRIT'S PRISON (Miro, 9 Dec: neither the roots nor the tree nor the glowing orb):
        # behind the altar a round stone well opens on the dark under the keep, and around it
        # an iron CAGE rises from its rim to the vault.  Inside, the spirit itself - no body,
        # only a slow column of pale mist turning up out of the deep (KeepGame) - and four
        # chains from the altar's corners hold the cage down.
        self.stump = q0 = hc + glm.vec3(0, 0, 6.0)
        self.cage_r = R = 2.3
        self.roots = None
        self.add("stone", M.transform(M.cylinder(R + 0.45, R + 0.55, 0.75, 32, uv_repeat=(6, 1)), T(q0.x, 0.0, q0.z)))
        self.add("iron", M.transform(M.cylinder(R - 0.05, R - 0.05, 0.05, 32), T(q0.x, 0.6, q0.z)))   # (the black water)
        n_bars, top_y = 30, WALL_H + 0.2
        ring = [q0 + glm.vec3(R * math.cos(2 * math.pi * i / n_bars), 0, R * math.sin(2 * math.pi * i / n_bars))
                for i in range(n_bars)]
        for b in ring:
            self.add("iron", M.segment(glm.vec3(b.x, 0.7, b.z), glm.vec3(b.x, top_y, b.z), 0.045, 0.045, 6))
        for y in (0.85, 3.4, 6.1, 8.8):
            for i in range(n_bars):
                a, b = ring[i], ring[(i + 1) % n_bars]
                self.add("iron", M.segment(glm.vec3(a.x, y, a.z), glm.vec3(b.x, y, b.z), 0.07, 0.07, 6))
        self.circles.append((q0.x, q0.z, R + 0.6))
        self.spirit = q0 + glm.vec3(0, 3.0, 0)
        self.point_lights.insert(0, ("spirit", self.spirit))          # the spirit's own pale light
        sp = self.sponza
        for q in (sp.point(-4.0, 4.8), sp.point(6.0, -4.8), C(8, 10), C(6, 5), C(6, 2)):
            self.items.append(Item("battery", glm.vec3(q.x, q.y, q.z)))           # lantern oil
        self.heart_centre = hc

    # ---- the doorways into the big rooms ------------------------------------------
    def _door(self, a, b, along, half, cond=None):
        """A doorway between grid cells a and b, centred at 'along' (x for a north-south
        edge, z for an east-west one), half as wide; cond() may close it (the gate)."""
        self.special.setdefault(frozenset((a, b)), []).append((along, half, cond))

    def _plan_doors(self):
        C = self.centre
        # the great hall's middle - moved 1.47 m so that the model's own side doorways
        # (bx = -11.58 in Blender) are exactly in line with the arches of the corridors
        sc = (C(9, 6) + C(16, 9)) * 0.5 + glm.vec3(0, 0, C(10, 6).z - ((C(9, 6) + C(16, 9)) * 0.5).z - 11.5805 * 1.6)
        self.sponza_c = sc
        self.side_z = C(10, 6).z                          # the side doorways (both sides of the hall)
        gate_open = lambda: self.gdoor > 0.6 and not self.inside
        for c in (7, 8):
            self._door((18, c), (19, c), self.gate_x, 5.6, gate_open)      # THE GATE (12 m)
            self._door((17, c), (16, c), sc.x, 1.8)                       # into the great hall
        self._door((10, 5), (10, 6), self.side_z, 0.85)                    # great hall -> the stair
        self._door((10, 9), (10, 10), self.side_z, 0.85)                   # great hall -> the way down

    # ---- outside: the courtyard before the gate, the castle, its great doors ------------
    def _build_gate(self):
        C, gx, gz = self.centre, self.gate_x, self.gate_z
        # THE CASTLE you saw from the woods (the Sketchfab model, a 12 m gate cut into its
        # front wall in Blender), 2.2 times bigger: the walls tower 40 m over you
        m = self._prop("k_castle", glm.vec3(gx, 0.0, gz + 27.5 * 2.2), -math.pi / 2, 2.2, tint=(0.5, 0.48, 0.46))
        self.castle_prop = self.props[-1]
        self.castle_prop.fog_scale = 0.35
        self.castle_prop.cast_shadow = False
        # the two great doors (the gothic door model, 5.2 times its size: 6 x 10 m each)
        for side in (-1, 1):
            self._prop("k_door", glm.vec3(gx, 0, gz), 0.0, 5.2, tint=(0.55, 0.5, 0.46))
            self.door_props.append((side, self.props[-1]))
        self._place_doors()
        # the courtyard: trodden snow, and a dark field beyond
        y0, y1 = C(21, 5), C(19, 10)
        cx, cz = (y0.x + y1.x) / 2, (y0.z + y1.z) / 2
        self.add("snow_drift", M.transform(M.box(6 * CELL, 0.2, 3 * CELL, uv_scale=0.25), T(cx, -0.1, cz)))
        self.add("stone", M.transform(M.box(260, 0.2, 140, uv_scale=0.05), T(cx, -0.25, cz - 60)))
        # torches either side of the gate, and fires high on the towers: the walls rise out of the dark
        for sx in (-1, 1):
            self._wall_torch_at(glm.vec3(gx + sx * 8.2, 7.0, gz - 0.9), (0, -1))
            self.point_lights.append(("fire", glm.vec3(gx + sx * 20.0, 26.0, gz - 3.0)))   # light on the towers
        for sx in (-1, 1):                                  # two fires light the gate
            q = glm.vec3(gx + sx * 9.0, 0, gz - 4.0)
            self._prop("k_brazier", q, 0.0, 1.6, block=1.0)
            self.fires.append(q + glm.vec3(0, 1.8, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.4, 0)))
        # the gate passage: walls of the great hall's own stone, 16 m wide, 15 m high
        z0, z1 = gz, self.sponza_c.z - 28.6
        mid, ln = (z0 + z1) / 2, z1 - z0
        for sx in (-1, 1):
            self.add("hall_wall", M.transform(M.box(1.6, 15.0, ln, uv_scale=0.12), T(gx + sx * 8.4, 7.5, mid)))
            self._wall_torch_at(glm.vec3(gx + sx * 7.5, 3.2, mid), (sx, 0))
        self.add("hall_wall", M.transform(M.box(18.4, 1.0, ln + 1.0, uv_scale=0.12), T(gx, 15.5, mid)))
        self.add("hall_floor", M.transform(M.box(16.0, 0.2, ln, uv_scale=0.15), T(gx, -0.1, mid)))

    def _wall_torch_at(self, at, n):
        """A wrought-iron gothic sconce (Sketchfab, CC-BY: see CREDITS.md - its blue flame cut
        away in Blender) on the wall at 'at'; n (x, z) points at the wall.  Our own amber fire
        burns in its cup."""
        k = 1.4
        u = -glm.normalize(glm.vec3(n[0], 0, n[1]))                   # (out of the wall)
        at = glm.vec3(at.x, at.y + 0.6, at.z) + u * (0.17 * k)        # its back plate on the wall
        m = self._prop("k_gtorch", at, math.atan2(u.x, u.z), k, tint=(0.55, 0.5, 0.46))
        tip = glm.vec3(m * glm.vec4(0, 0.62, 0.09, 1))
        self.torches.append(tip)
        self.point_lights.append(("walltorch", tip))

    def _model_box(self, room, x0, x1, y0, y1, z0, z1, mat):
        """A box given in a big room's MODEL coordinates (Blender, Z up): lines the passages
        cut through its walls."""
        s = room.s
        c = room.point((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2 * s + room.y0)
        m = glm.rotate(T(c.x, c.y, c.z), room.a, UP)
        self.add(mat, M.transform(M.box((x1 - x0) * s, (z1 - z0) * s, (y1 - y0) * s, uv_scale=0.25), m))

    def update_doors(self, dt, pos, sound):
        """The doors open by themselves when the wraith comes near, and close behind it."""
        for d in self.autodoors:
            near = glm.length(glm.vec3(pos.x, 0, pos.z) - d.centre) < d.reach and (d.cond is None or d.cond())
            if near and d.t == 0.0:
                sound("gate", 0.35)
            d.t = min(1.0, d.t + dt * 0.9) if near else max(0.0, d.t - dt * 0.5)
            d.place()

    def _place_doors(self):
        """The door leaves turn on their hinges by self.gdoor (0 shut .. 1 open, inwards)."""
        th = 1.75 * self.gdoor
        for side, prop in self.door_props:
            hinge = glm.vec3(self.gate_x + side * 6.15, 0, self.gate_z + 2.2)
            m = glm.rotate(T(hinge.x, 0, hinge.z), th if side > 0 else -th, UP)
            m = glm.translate(m, glm.vec3(-side * 3.1, 0, 0))
            prop.matrix = glm.scale(m, glm.vec3(5.2))

    def update_gate(self, dt, pos, sound):
        """Open as you come near; once you are through, they SLAM shut behind you."""
        if not self.inside:
            near = math.hypot(pos.x - self.gate_x, pos.z - self.gate_z) < 20.0
            if near and self.gdoor == 0.0:
                sound("gate", 1.0)
            if near:
                self.gdoor = min(1.0, self.gdoor + dt * 0.3)
            if pos.z > self.gate_z + 9.0:
                self.inside = True
                sound("gate", 1.0)
                sound("hit", 0.8)
        else:
            self.gdoor = max(0.0, self.gdoor - dt * 1.4)
            if self.gdoor < 0.02:
                self.castle_prop.hidden = True             # (inside now: the outer walls are not needed)
        self._place_doors()

    # ---- THE GREAT HALL: Sponza, 1.6 times: a 42 m colonnade open to the night ---------
    def _build_great_hall(self):
        sc = self.sponza_c
        z = self.side_z
        doors = [(sc.x - 1.9, sc.x + 1.9, sc.z - 33.6, sc.z - 27.0, -0.45),             # the entrance
                 (sc.x - 16.0, sc.x - 8.8, z - 0.85, z + 0.85, 0.0),                   # to the stair
                 (sc.x + 8.8, sc.x + 16.0, z - 0.85, z + 0.85, 0.0)]                   # the way down
        self.sponza = sp = BigRoom(self, "k_sponza", sc, math.pi / 2, 1.6, -1.1 * 1.6,
                                   (0.5, 0.47, 0.44), (16.0, 33.6), doors)
        self.big.append(sp)
        # THE SIDE DOORS: the hall's own carved metal doors (cut out of the model in Blender,
        # tools/blender/edit_model.py) swing open as you come; behind them a passage is cut
        # through the wall.  The west side had only a blind niche: it gets the same doors.
        hy = 1.16 * 1.6 + sp.y0
        for by, turn in ((-5.65, 0.0), (9.28, math.pi)):
            xl, xr = (-12.278, -10.883) if turn == 0.0 else (-10.883, -12.278)
            leaves = []
            for name, x, sign in (("k_spdoor_l", xl, -1.0), ("k_spdoor_r", xr, 1.0)):
                self._prop(name, sp.point(x, by, hy), 0.0, 1.6, tint=(0.5, 0.47, 0.44))
                leaves.append((self.props[-1], sp.point(x, by, hy), sp.a + turn, sign, 1.6))
            self.autodoors.append(AutoDoor(leaves, sp.point(-12.278, by, 0), sp.point(-10.883, by, 0)))
            # (west: the door stands at the back of a short bay; the passage is lined from
            # the nave on - Miro, 9 Dec: "on the left it has no wall and can be entered")
            y_in, y_out = (by, -10.0) if by < 0 else (6.45, 10.0)
            y0, y1 = min(y_in, y_out), max(y_in, y_out)
            for x0, x1, z0, z1, mat in ((-12.45, -12.27, 1.1, 3.42, "hall_wall"), (-10.89, -10.71, 1.1, 3.42, "hall_wall"),
                                        (-12.45, -10.71, 3.42, 3.62, "hall_wall"), (-12.27, -10.89, 0.98, 1.1, "hall_floor")):
                self._model_box(sp, x0, x1, y0, y1, z0, z1, mat)
        # the west bay before that door: walled up beside and above the passage, floor to vault
        self._model_box(sp, -13.7, -12.27, 6.4, 6.62, 1.1, 7.2, "hall_wall")
        self._model_box(sp, -12.45, -10.6, 6.4, 6.62, 3.42, 7.2, "hall_wall")
        for x0_, x1_, y0_, y1_ in ((-13.7, -12.27, 6.4, 9.4),):
            a_, b_ = sp.point(x0_, y0_), sp.point(x1_, y1_)
            self.boxes.append((min(a_.x, b_.x), max(a_.x, b_.x), min(a_.z, b_.z), max(a_.z, b_.z)))
        self.add("bricks", M.transform(M.box(32, 0.3, 64, uv_scale=0.1), T(sc.x, -2.1, sc.z)))   # (the map)
        # THE HALL'S TRUE AXIS: the model's nave is centred on model y = 0.5, not 0 (its walls
        # stand at y = -5.5 and 6.5), so everything on the axis is set on ax, not on sc.x
        ax = sp.point(0.0, 0.5).x
        self.hall_axis = ax
        wx_e, wx_w = sp.point(0.0, -5.5).x, sp.point(0.0, 6.5).x          # the nave's two side walls
        fy = 1.13 * 1.6 + sp.y0                                            # the floor of the model
        # an even floor over the nave: the scan's floor has thin seams with smeared texture
        # (dark lines that look like steps); one clean slab hides them
        z_a, z_b = sp.point(9.82, 0.0).z, sp.point(-13.4, 0.0).z           # (to the top of the steps down)
        self.add("hall_floor", M.transform(M.box(wx_e - wx_w - 0.1, 0.04, z_b - z_a, uv_scale=0.42),
                                           T(ax, fy + 0.01, (z_a + z_b) / 2)))
        fy += 0.03
        # the lord's HIGH SEAT at the far end: a red runner the length of the nave, a dais of
        # four steps, the black horned throne, torn banners and fire either side of it
        # The throne stands in the hall's end ALCOVE (6.4 m wide between low walls, model
        # x < -13), its back to the end wall.  The lowest step is wide out in the nave.
        top = sp.point(-17.15, 0.5).z                                       # the alcove's back wall
        al = sp.point(-12.9, 0.5).z                                         # where the alcove begins
        steps = [(11.0, top - 8.4), (6.2, top - 6.6), (5.2, top - 5.0), (4.2, top - 3.4)]   # (width, front)
        for k, (w, f) in enumerate(steps):
            y = fy + 0.16 + 0.32 * k
            if f < al:                                                      # out in the nave: wide ...
                self.add("hall_floor", M.transform(M.box(w, 0.32, al - f, uv_scale=0.3), T(ax, y, (f + al) / 2)))
                f = al
            ww = min(w, 6.2)                                                # ... in the alcove: narrow
            self.add("hall_floor", M.transform(M.box(ww, 0.32, top - f, uv_scale=0.3), T(ax, y, (f + top) / 2)))
        self.boxes.append((ax - 5.5, ax + 5.5, steps[0][1], al))
        self.boxes.append((ax - 3.1, ax + 3.1, al, top))
        for k in range(3):                                                  # the runner climbs the steps
            f0, f1 = steps[k][1], steps[k + 1][1]
            self.add("velvet", M.transform(M.box(2.4, 0.03, f1 - f0, uv_scale=0.5), T(ax, fy + 0.335 + 0.32 * k, (f0 + f1) / 2)))
            w1 = steps[k + 1][0]
            for sx in (-1, 1):                                              # candles at the corners
                self._prop("k_candles", glm.vec3(ax + sx * (w1 / 2 - 0.45), fy + 0.32 * (k + 2), f1 + 0.4),
                           float(self.rng.uniform(0, 6.28)), 0.85)
        f0 = steps[0][1]
        self.add("velvet", M.transform(M.box(2.4, 0.02, f0 - z_a, uv_scale=0.5), T(ax, fy + 0.012, (f0 + z_a) / 2)))
        for sx in (-1, 1):
            self.point_lights.append(("candle", glm.vec3(ax + sx * 2.4, fy + 1.3, steps[1][1] + 0.6)))
        self.throne = glm.vec3(ax, fy + 1.28, top - 1.8)
        self._prop("k_throne", self.throne, math.pi, 2.4, tint=(0.42, 0.38, 0.38))
        self.point_lights.append(("throne", glm.vec3(ax, 7.5, top - 5.0)))     # a red glow falls on the seat
        self.portrait_scale = 2.0
        self.portrait = glm.vec3(ax, 9.8, top - 0.1)
        self._prop("k_frame", glm.vec3(self.portrait.x, self.portrait.y - 0.8 * self.portrait_scale, self.portrait.z),
                   math.pi, self.portrait_scale, tint=(0.8, 0.75, 0.6))
        self.point_lights.append(("candle", glm.vec3(ax, 7.0, top - 2.6)))       # light on the portrait
        self.banners = []                                                   # (Miro: no red cloths)
        # the entrance hall: on its east side two empty rooms open off it (a sunken pit and a
        # high ledge, Miro: "a hollow space with nothing in it"): one clean wall across both
        self._model_box(sp, 9.9, 18.2, -1.35, -0.98, 0.3, 6.6, "hall_wall")
        a_, b_ = sp.point(9.9, -1.35), sp.point(18.2, -0.98)
        self.boxes.append((min(a_.x, b_.x), max(a_.x, b_.x), min(a_.z, b_.z), max(a_.z, b_.z)))
        # the blind niche to the right of the alcove (Miro: "a weird carved corner you can't
        # go into"): walled up
        self._model_box(sp, -17.8, -12.8, 3.05, 6.7, 1.1, 6.5, "hall_wall")
        # Elinor's tomb, on the axis, where the lord may look upon her from his high seat;
        # a cluster of candles at its head and at its foot
        self.tomb = glm.vec3(ax, fy, sc.z + 12.0)
        self._prop("k_tomb", self.tomb, math.pi / 2, 2.6, tint=(0.72, 0.72, 0.74), block=2.9)
        for q in (glm.vec3(0, 0, 4.6), glm.vec3(0, 0, -4.6)):
            self._prop("k_candles", self.tomb + q, float(self.rng.uniform(0, 6.28)))
            self.point_lights.append(("candle", self.tomb + q + glm.vec3(0, 0.55, 0)))
        # fires: in the four corners of the nave, and either side of the dais
        for q in (glm.vec3(wx_w + 2.4, 0, z_a + 1.8), glm.vec3(wx_e - 2.4, 0, z_a + 1.8),
                  glm.vec3(wx_w + 1.7, 0, sc.z - 6.0), glm.vec3(wx_e - 1.7, 0, sc.z - 6.0),
                  glm.vec3(ax - 7.0, 0, top - 7.6), glm.vec3(ax + 7.0, 0, top - 7.6)):
            q.y = fy
            self._prop("k_brazier", q, 0.0, 1.4, block=0.95)
            self.fires.append(q + glm.vec3(0, 1.55, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.2, 0)))
        # the two side doorways (to the grand stair, and down to the dungeon): torches either
        # side of each, on the walls, so they show from across the hall
        for wx, sx in ((wx_e - 0.05, 1), (wx_w + 0.05, -1)):
            for dz in (-2.4, 2.4):
                self._wall_torch_at(glm.vec3(wx, 2.6, self.side_z + dz), (sx, 0))
        # and down the length of the nave, on both walls (Miro: "torches on the walls")
        # The side walls have a door or a window every 4 m of the model (centred on x = -11.75
        # + 4k): the torches hang on the bare piers BETWEEN them (Miro: "torches on walls only,
        # never on a door or a window")
        self.nave_torch_z = []
        for bx in (-5.75, -1.75, 2.25, 6.25):
            z_ = sp.point(bx, 0.0).z
            self.nave_torch_z.append(z_)
            for wx, sx in ((wx_e - 0.05, 1), (wx_w + 0.05, -1)):
                self._wall_torch_at(glm.vec3(wx, 2.6 + fy, z_), (sx, 0))
        for sx in (-1, 1):                     # the alcove walls: two each, clear of the window
            for dz in (1.3, 6.0):
                self._wall_torch_at(glm.vec3(ax + sx * 3.2, 2.9 + fy, top - dz), (sx, 0))

    # ---- THE GRAND STAIR: Margam Castle's staircase, 1.5 times ----------------------------
    def _build_stair_hall(self):
        C = self.centre
        hc = C(11, 4)
        # Margam's staircase at TWICE its size (Miro, 9 Dec: "a big hall with a staircase in
        # it").  It grows away from its doorway, which stays where the great hall's west
        # passage meets it: model (-6.33..-8, 4.2..6.47) -> world (hc.x+9.5..12, hc.z+6.3..9.7)
        # Miro, 9 Dec (later): "the hall bigger, the staircase the same, a space in front of it".
        # So the staircase room stands 12 m further back, its doorway wall is cut away
        # (Blender, --hole: model x -8.7..-6.2 up to 13 m) and a stone FORE-HALL is built
        # between it and the passage from the great hall: one open hall, the stair at its end.
        s = 2.0
        c = glm.vec3(hc.x + 9.5 - 6.333 * s - 12.0, 0.0, hc.z + 8.0 - 5.333 * s)
        xa, x1 = c.x + 12.2, hc.x + 11.8                    # the fore-hall: from the cut to the passage
        zs, zn = c.z - 14.9, c.z + 13.0                     # its south and north walls (the room's own)
        doors = [(xa - 0.3, c.x + 17.6, zs, zn, 0.1)]      # (where the wall was cut away: floor)
        self.stair = st = BigRoom(self, "k_stair", c, math.pi, s, 0.0, (0.45, 0.42, 0.39), (15.2, 16.0), doors)
        self.big.append(st)
        self.add("bricks", M.transform(M.box(32, 0.3, 32, uv_scale=0.1), T(c.x, -0.3, c.z)))
        # braziers at the foot of the stair, each just outside its pillar (the scan is turned a
        # little, so the two pillars are not level: model (-3.75, 1.25) and (-3.0, -2.25))
        for bx, by in ((-4.35, 2.45), (-3.6, -3.45)):
            q = st.point(bx, by, 0.15)
            self._prop("k_brazier", q, 0.0, 1.5, block=1.0)
            self.fires.append(q + glm.vec3(0, 1.65, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.3, 0)))
        # THE FORE-HALL: floor, walls, a flat stone ceiling level with the top of the cut
        H = 13.4
        xm = (xa + x1) / 2
        self.add("hall_floor", M.transform(M.box(x1 - xa + 0.8, 0.2, zn - zs, uv_scale=0.18), T(xm - 0.4, -0.1, (zs + zn) / 2)))
        self.add("hall_wall", M.transform(M.box(x1 - xa + 1.5, 0.8, zn - zs + 1.4, uv_scale=0.12), T(xm - 0.35, H + 0.4 - 0.8, (zs + zn) / 2)))
        d0, d1 = hc.z + 6.85, hc.z + 9.15                   # the doorway from the great hall
        walls = [(xa - 1.7, x1 + 0.7, zn, zn + 0.7, 0.0, H), (xa - 1.7, x1 + 0.7, zs - 0.7, zs, 0.0, H),
                 (x1, x1 + 0.7, zs, d0, 0.0, H), (x1, x1 + 0.7, d1, zn, 0.0, H), (x1, x1 + 0.7, d0, d1, 3.75, H)]
        for x0_, x1_, z0_, z1_, y0_, y1_ in walls:
            self.add("hall_wall", M.transform(M.box(x1_ - x0_, y1_ - y0_, z1_ - z0_, uv_scale=0.25),
                                              T((x0_ + x1_) / 2, (y0_ + y1_) / 2, (z0_ + z1_) / 2)))
            if y0_ == 0.0:
                self.boxes.append((x0_, x1_, z0_, z1_))
        # torches on the walls (Miro: no fire pits on the floor here): two on each side wall,
        # three along the end wall
        for x_ in (xm - 3.2, xm + 3.2):
            self._wall_torch_at(glm.vec3(x_, 2.6, zs), (0, -1))
            self._wall_torch_at(glm.vec3(x_, 2.6, zn), (0, 1))
        for z_ in (c.z - 11.0, c.z - 4.0, c.z + 3.0):
            self._wall_torch_at(glm.vec3(x1, 2.6, z_), (1, 0))
        ch = glm.vec3(xm, H - 5.5, c.z - 1.0)                                # and a chandelier
        self._prop("k_chandelier", ch, 0.0, 2.6, tint=(0.6, 0.55, 0.5))
        self.add("iron", M.segment(ch + glm.vec3(0, 3.3, 0), glm.vec3(ch.x, H, ch.z), 0.06, 0.06, 5))
        self.point_lights.append(("chandelier", ch + glm.vec3(0, 0.7, 0)))
        # the blind arches at the head of the stair and under it: a shut oak door in each
        # (Miro: "actual looking doors, even if they won't open")
        for bx, by, y in ((7.66, 1.3, 8.1), (7.6, 1.35, 0.2)):
            q = st.point(bx, by, y)
            self._prop("k_door", q, math.pi / 2, 2.0, tint=(0.5, 0.45, 0.4))
        for bx, by, y in ((6.25, 5.6, 9.0), (7.1, -5.1, 9.5)):   # and up on the gallery, in its corners
            q = st.point(bx, by, y)
            self._prop("k_brazier", q, 0.0, 1.3)
            self.fires.append(q + glm.vec3(0, 1.45, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.1, 0)))
        ch = st.point(0.5, 0.5, 14.0 / 1.5 * s)            # a chandelier hangs in the stairwell
        self._prop("k_chandelier", ch, 0.0, 3.2, tint=(0.6, 0.55, 0.5))
        self.add("iron", M.segment(ch + glm.vec3(0, 4.2, 0), glm.vec3(ch.x, 27.0 / 1.5 * s, ch.z), 0.07, 0.07, 5))
        self.point_lights.append(("chandelier", ch + glm.vec3(0, 0.8, 0)))
        q = st.point(6.5, 0.0, 4.1 * s)
        self.items.append(Item("battery", q))               # lantern oil, for those who climb

    # ---- where can you stand? -----------------------------------------------------------
    def big_at(self, x, z):
        for b in self.big:
            if b.inside(x, z):
                return b
        return None

    def floors_at(self, x, z):
        b = self.big_at(x, z)
        if b is not None:
            return b.floors(x, z)
        return [0.0] if self.cell_of(x, z) in self.cells else []

    def step_ok(self, old, new):
        """In the big rooms: may the wraith move from old to new?  Only if there is a floor
        there within a step up (0.6 m) or a short drop (1.3 m) - balustrades, pillars,
        the stair's sides and the scanned walls all stop you."""
        for d in self.autodoors:                              # a shut door
            if d.stops(old, new):
                return False
        if self.big_at(new.x, new.z) is None and self.big_at(old.x, old.z) is None:
            return True
        d = glm.vec3(new.x - old.x, 0, new.z - old.z)
        probes = [new]
        if glm.length(d) > 1e-5:
            probes.append(new + glm.normalize(d) * 0.3)
        for q in probes:
            if not any(old.y - 1.3 <= f <= old.y + 0.6 for f in self.floors_at(q.x, q.z)):
                return False
            b = self.big_at(q.x, q.z)
            if b is not None and b is self.big_at(old.x, old.z) and b.wall_between(old, q):
                return False                                  # a thin wall (seen from the side)
        return True

    def _build_heart_tree(self, base):
        """THE GREATER SPIRIT has no body: it is the OLD WOOD itself - here, one great dead tree
        in the heart of the keep.  Built by RECURSION like the forest's bare trees (each branch
        splits into two or three thinner ones), with a flare of roots at its foot that dive back
        into the floor.  Returned as one mesh: KeepGame draws it with a slow pale breath of light."""
        rng = np.random.default_rng(1977)
        geos = []

        def grow(p, d, length, radius, depth):
            # a crooked limb of three pieces, thinning as it goes
            q = p
            for i in range(3):
                bend = glm.vec3(rng.uniform(-0.18, 0.18), rng.uniform(-0.05, 0.05), rng.uniform(-0.18, 0.18))
                d = glm.normalize(d + bend)
                e = q + d * (length / 3)
                r0, r1 = radius * (1 - 0.1 * i), radius * (0.9 - 0.1 * i)
                sides = 12 if radius > 0.3 else 8 if radius > 0.1 else 5
                geos.append(M.segment(q, e, r0, r1, sides, 0.5))
                if radius > 0.1:
                    geos.append(M.transform(M.sphere(r1 * 1.02, sides, 5), T(e.x, e.y, e.z)))   # (no gap at the joint)
                q = e
            if depth == 0:
                return
            for _ in range(2 if rng.random() < 0.6 else 3):
                axis = glm.normalize(glm.cross(d, glm.vec3(rng.uniform(-1, 1), rng.uniform(-0.2, 0.2), rng.uniform(-1, 1))))
                nd = glm.vec3(glm.rotate(glm.mat4(1.0), rng.uniform(0.4, 0.85), axis) * glm.vec4(d, 0))
                nd = glm.normalize(nd + glm.vec3(0, 0.1, 0))
                grow(q, nd, length * rng.uniform(0.66, 0.8), radius * 0.6, depth - 1)

        trunk = glm.vec3(base.x, -0.4, base.z)
        grow(trunk, glm.normalize(glm.vec3(0.05, 1, -0.08)), 4.6, 1.3, 6)
        # the root flare: thick roots leave the trunk and dive back into the floor
        for k in range(7):
            ang = k * 2 * math.pi / 7 + rng.uniform(-0.25, 0.25)
            out = glm.vec3(math.cos(ang), 0, math.sin(ang))
            a = glm.vec3(base.x, 1.3, base.z) + out * 0.75
            m = glm.vec3(base.x, 0.25, base.z) + out * rng.uniform(1.6, 2.1)
            e = glm.vec3(base.x, -0.35, base.z) + out * rng.uniform(2.6, 3.3)
            r = rng.uniform(0.42, 0.55)
            geos.append(M.segment(a, m, r, r * 0.6, 10, 0.5))
            geos.append(M.transform(M.sphere(r * 0.6, 10, 5), T(m.x, m.y, m.z)))
            geos.append(M.segment(m, e, r * 0.6, r * 0.3, 10, 0.5))
        return M.Mesh(M.merge(geos))

    # ---- what the game asks a world for -------------------------------------
    def height(self, x, z):
        return np.zeros_like(np.asarray(x, float))

    def ground(self, x, z):
        return 0.0 * x

    def walk_height(self, x, z, y=None):
        b = self.big_at(x, z)
        if b is not None:                                        # the big rooms: treads and galleries
            return b.floor_at(x, z, 0.0 if y is None else y)
        return 0.0

    def in_water(self, x, z):
        return False

    def path_dist(self, x, z):
        return 99.0

    def door_matrices(self):
        return []

    def passed_gate(self, pos):
        return False

    def _blocked_edge(self, r, c, dr, dc, lateral):
        """Can you NOT pass from cell (r, c) towards (r+dr, c+dc)?  lateral = how far from
        the middle of that edge you are (only a doorway's arch lets you through)."""
        here, there = self.cells.get((r, c)), self.cells.get((r + dr, c + dc))
        if there is None:
            return True
        if there == here:
            return False
        if {(r, c), (r + dr, c + dc)} == set(HEART_DOOR) and self.gate_open < 0.6:
            return True                                   # the iron bars before the heart
        if here in BIG or there in BIG:                   # only through the planned doorways
            q = self.centre(r, c)
            at = (q.x if dr else q.z) + lateral
            for along, half, cond in self.special.get(frozenset(((r, c), (r + dr, c + dc))), ()):
                if abs(at - along) < half and (cond is None or cond()):
                    return False
            return True
        return abs(lateral) > DOOR_HALF

    def collide(self, pos, radius):
        """Keep pos inside the floor cells: walls stop you, doorways only let you through
        their arch.  Then push out of props (circles) and boxes like outdoors."""
        x, z = pos.x, pos.z
        r, c = self.cell_of(x, z)
        if (r, c) not in self.cells:                      # inside rock: back to the nearest floor cell
            best = min(self.cells, key=lambda k: glm.length(self.centre(*k) - glm.vec3(x, 0, z)))
            r, c = best
            q = self.centre(r, c)
            x = min(max(x, q.x - CELL / 2 + MARGIN), q.x + CELL / 2 - MARGIN)
            z = min(max(z, q.z - CELL / 2 + MARGIN), q.z + CELL / 2 - MARGIN)
        q = self.centre(r, c)
        m = MARGIN + radius
        if self.cells[(r, c)] in "ps":                    # a big room: its floors decide (step_ok)
            return World.collide(self, glm.vec3(x, pos.y, z), radius)
        if self._blocked_edge(r, c, 0, 1, z - q.z):
            x = min(x, q.x + CELL / 2 - m)
        if self._blocked_edge(r, c, 0, -1, z - q.z):
            x = max(x, q.x - CELL / 2 + m)
        if self._blocked_edge(r, c, -1, 0, x - q.x):
            z = min(z, q.z + CELL / 2 - m)
        if self._blocked_edge(r, c, 1, 0, x - q.x):
            z = max(z, q.z - CELL / 2 + m)
        out = World.collide(self, glm.vec3(x, pos.y, z), radius)
        out.x = min(max(out.x, -self.cols * CELL / 2), self.cols * CELL / 2)
        return out

    def door_test(self):
        """Walk from the middle of every room cell into each neighbouring room (through the
        doorway between them) using the real collision; returns the doorways that block."""
        bad = []
        for (r, c), room in self.cells.items():
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                other = self.cells.get((r + dr, c + dc))
                if other is None or other == room or {(r, c), (r + dr, c + dc)} == set(HEART_DOOR) \
                        or room in BIG or (other or "#") in BIG:
                    continue
                a, b = self.centre(r, c), self.centre(r + dr, c + dc)
                p = glm.vec3(a)
                for _ in range(int(CELL / 0.08) + 40):
                    to = b - p
                    if glm.length(to) < 0.3:
                        break
                    p = self.collide(p + glm.normalize(to) * 0.08, 0.3)
                if glm.length(b - p) > 0.5:
                    bad.append(((r, c), (r + dr, c + dc)))
        return bad

    def camera_blocked(self, pts):
        """The camera may not go into the rock, through a wall or a pillar, or up into a vault:
        in the big rooms a point is solid where there is no floor under it (walls, pillars,
        balustrades); in the kit the walls lean in as they rise into the vault."""
        pts = np.asarray(pts, float)
        out = np.zeros(len(pts), bool)
        jail = getattr(self, "cam_boxes", [])
        for k, (x, y, z) in enumerate(pts):
            hit = False
            for i, (x0, x1, z0, z1, _) in enumerate(jail):
                if x0 - 0.15 < x < x1 + 0.15 and z0 - 0.15 < z < z1 + 0.15:
                    hit = i < len(jail) - 1 or y > self.jail_roof
                    if hit:
                        break
            if hit:
                out[k] = True
                continue
            b = self.big_at(x, z)
            if b is not None:
                fl = b.floors(x, z)
                out[k] = (not fl) or y < fl[0] + 0.15 or y > (34.0 if b is self.stair else 26.0)
                continue
            r, c = self.cell_of(x, z)
            room = self.cells.get((r, c))
            if room is None:
                out[k] = True
                continue
            q = self.centre(r, c)
            if room in "vy":
                top, lim = (14.0, CELL / 2 - 0.6) if room == "v" else (30.0, CELL / 2 - 0.3)
            else:
                top = WALL_H - 1.6
                lim = CELL / 2 - WALL_IN - 0.35 - max(0.0, y - 4.0) * 0.35       # the vault leans in
            if y > top:
                out[k] = True
                continue
            def wall(dr, dc, d, lateral):
                return d > lim and self._blocked_edge(r, c, dr, dc, lateral)
            if (wall(0, 1, x - q.x, z - q.z) or wall(0, -1, q.x - x, z - q.z)
                    or wall(-1, 0, z - q.z, x - q.x) or wall(1, 0, q.z - z, x - q.x)):
                out[k] = True
        return out


def paint_portrait():
    """Lord Edric Vane, in oils: a dark hall, a tall figure in a black cloak, a pale
    narrow face under a circlet - and in his hand, the SAME old lantern the wraith
    carries.  Painted with Pillow shapes, then blurred and crackled like old varnish."""
    W, H = 640, 426
    img = Image.new("RGB", (W, H), (18, 14, 11))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(5)
    for k in range(60):                                    # a murky background of brush dabs
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        r = rng.uniform(20, 70)
        v = int(rng.uniform(18, 40))
        d.ellipse([x - r, y - r * 0.6, x + r, y + r * 0.6], fill=(v + 8, v + 2, v - 4))
    d.ellipse([W * 0.55, H * 0.05, W * 0.95, H * 0.55], fill=(58, 44, 30))   # warm light behind
    cx = W * 0.42
    d.polygon([(cx - 70, H), (cx - 48, H * 0.36), (cx, H * 0.27), (cx + 48, H * 0.36), (cx + 78, H)], fill=(10, 9, 9))
    d.polygon([(cx - 30, H * 0.36), (cx, H * 0.47), (cx + 30, H * 0.36)], fill=(70, 18, 16))     # a red collar
    d.ellipse([cx - 22, H * 0.12, cx + 22, H * 0.3], fill=(150, 132, 112))                      # the face
    d.rectangle([cx - 20, H * 0.29, cx + 20, H * 0.33], fill=(120, 104, 88))
    d.line([(cx - 9, H * 0.19), (cx - 3, H * 0.19)], fill=(40, 30, 25), width=3)                 # cold eyes
    d.line([(cx + 3, H * 0.19), (cx + 9, H * 0.19)], fill=(40, 30, 25), width=3)
    d.line([(cx - 6, H * 0.26), (cx + 6, H * 0.26)], fill=(70, 40, 35), width=2)
    d.polygon([(cx - 24, H * 0.13), (cx - 16, H * 0.06), (cx - 8, H * 0.11), (cx, H * 0.04), (cx + 8, H * 0.11),
               (cx + 16, H * 0.06), (cx + 24, H * 0.13)], fill=(150, 118, 50))                   # the circlet
    lx, ly = cx + 95, H * 0.62                                                                   # THE LANTERN
    d.line([(cx + 40, H * 0.5), (lx, ly - 34)], fill=(12, 10, 10), width=14)                    # his arm
    d.arc([lx - 14, ly - 46, lx + 14, ly - 20], 180, 360, fill=(90, 70, 40), width=3)
    d.rectangle([lx - 12, ly - 30, lx + 12, ly - 24], fill=(90, 70, 40))
    d.ellipse([lx - 14, ly - 26, lx + 14, ly + 8], fill=(255, 190, 90))
    d.rectangle([lx - 15, ly + 6, lx + 15, ly + 14], fill=(90, 70, 40))
    img = img.filter(ImageFilter.GaussianBlur(1.6))
    a = np.asarray(img, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    lantern = np.exp(-(((xx - lx) ** 2 + (yy - ly) ** 2) / (2 * 55.0 ** 2)))[..., None]
    a += lantern * np.array([90, 50, 15])                                                        # its warm glow
    crack = rng.random((H, W)) < 0.004
    a[crack] *= 0.5
    vign = 1.0 - 0.55 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)[..., None]
    a = np.clip(a * vign * 0.9 + 6, 0, 255).astype(np.uint8)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.rectangle([W / 2 - 110, H - 34, W / 2 + 110, H - 8], fill=(70, 55, 30))                   # a brass plate
    d.text((W / 2 - 92, H - 28), "EDRIC VANE  -  LORD OF BLACKMERE", fill=(20, 15, 8))
    return img


# ======================================================================
class KeepGame:
    """The game side of Chapter III: the two soul flames, the bars before the heart,
    the spirit's lines and riddles, and the FINALE."""
    REACH = 1.9

    def __init__(self, game):
        self.game = game
        w = self.world = game.world
        self.flames = {"elinor": w.tomb + glm.vec3(0, 2.7, 0), "wren": w.wren + glm.vec3(0, 1.3, 0)}
        self.taken = set()
        w.cell_gate.cond = lambda: "elinor" in self.taken     # Wren's gate opens for the mother's flame
        self.queue = []
        t = 3.0
        for line in INTRO_LINES:
            self.queue.append([t, line, 7.0])
            t = 0.5
        self.queue.append([0.5, self.riddle_text(), 11.0])
        self.bars = models.get("kit/bars", game.tex["white"], keep_origin=True)
        self.portrait_tex = texture_from_image(paint_portrait(), repeat=False)
        self.quad = M.Mesh(M.box(1.6, 1.06, 0.01))
        self.finale = None                     # None, or seconds since the finale began
        self.choice = None
        self.banners = []
        try:                                   # torn banners: real cloth (cloth.py, Verlet integration)
            from cloth import Cloth
            for k, b in enumerate(w.banners):
                cl = Cloth(cols=8, rows=14, length=5.0, width_top=2.2, flare=1.05,
                           rng=np.random.default_rng(20 + k), tatter=0.3, stiffness=4, drag=0.8)
                self.banners.append((b, cl))
        except Exception as e:
            print("banners off:", e)

    # ---- what the spirit says ---------------------------------------------------
    def target(self):
        for n in ("elinor", "wren"):
            if n not in self.taken:
                return n
        return None

    def riddle_text(self):
        n = self.target()
        return RIDDLES[n] if n else OPEN_LINE

    def repeat_riddle(self):
        if self.finale is None and (self.game.caption is None or not self.queue):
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
            pass                                   # (the spirit SPEAKS now: spirit.py)

    # ---- per frame ------------------------------------------------------------------
    def update(self, dt):
        g, w = self.game, self.world
        p = g.player.pos
        w.update_gate(dt, p, g.sound)
        w.update_doors(dt, p, g.sound)
        self._speak(dt)
        for tip in w.torches:                              # the wall torches burn: a small amber fire
            if glm.length(tip - p) < 30:
                n = int(dt * 50 + g.rng.random())
                if n:
                    g.particles.emit(tip, n, (0.07, 0.02, 0.07), (0, 1.1, 0), (0.15, 0.3, 0.15),
                                     (1.0, 0.45 + 0.2 * g.rng.random(), 0.12, 0.85), 0.45, 0.2)
                if g.rng.random() < dt * 3:
                    g.particles.emit(tip + glm.vec3(0, 0.2, 0), 1, (0.1, 0.05, 0.1), (0, 1.8, 0), (0.4, 0.6, 0.4),
                                     (1.0, 0.6, 0.2, 1.0), 1.6, 0.025)
        gate = w.cell_gate                                  # the cell's gate: shut till the mother's flame is taken
        if "elinor" not in self.taken and glm.length(glm.vec3(p.x, 0, p.z) - gate.centre) < 2.6:
            if not getattr(self, "_iron_said", False):
                self._iron_said = True
                g.say("The iron will not yield. Not yet.", 3.5)
        else:
            self._iron_said = False
        for n, f in list(self.flames.items()):
            if n in self.taken:
                continue
            if g.rng.random() < dt * 30:
                g.particles.emit(f, 1, (0.06, 0.04, 0.06), (0, 0.9, 0), (0.15, 0.3, 0.15),
                                 (0.5, 0.75, 1.0, 0.9), 0.7, 0.16)
            reach = self.REACH + (2.6 if n == "elinor" else 0.0)       # (the tomb keeps you 2.9 m off)
            if math.hypot(f.x - p.x, f.z - p.z) < reach:
                self.take(n, f)
        if w.gate_unlocked:
            w.gate_open = min(1.0, w.gate_open + dt * 0.4)
        # THE SPIRIT in its cage: a column of pale mist turning slowly up out of the well -
        # three strands wind round each other (each puff leaves along the turn, so they spiral),
        # with a soft haze in the middle and motes that rise to the vault.  At the finale it
        # stirs: faster, brighter, thicker.
        if glm.length(w.heart_centre - p) < 34:
            stir = 1.0 if self.finale is None else 1.0 + 1.5 * min(1.0, self.finale / 6.0)
            q0, R = w.stump, w.cage_r
            for _ in range(int(dt * 70 * stir) + (g.rng.random() < (dt * 70 * stir) % 1)):
                k = g.rng.integers(3)
                y = g.rng.uniform(0.7, 2.0)
                a = g.time * 0.9 * stir + k * 2.094 + y * 0.9
                r = R * g.rng.uniform(0.25, 0.6)
                pos = q0 + glm.vec3(r * math.cos(a), y, r * math.sin(a))
                tan = glm.vec3(-math.sin(a), 0, math.cos(a)) * (0.45 * stir)
                g.particles.emit(pos, 1, (0.05, 0.05, 0.05), (tan.x, 1.6 * stir, tan.z), (0.12, 0.2, 0.12),
                                 (0.72, 0.8, 0.66, 0.15), 3.6, 0.7, additive=False)
            if g.rng.random() < dt * 14 * stir:                             # the haze at its heart
                g.particles.emit(q0 + glm.vec3(0, 1.2, 0), 1, (0.5, 0.3, 0.5), (0, 1.1, 0), (0.12, 0.3, 0.12),
                                 (0.85, 0.9, 0.78, 0.07), 4.5, 1.3, additive=False)
            if g.rng.random() < dt * 30 * stir:                             # and motes of light
                g.particles.emit(q0 + glm.vec3(0, 1.0, 0), 1, (R * 0.6, 0.3, R * 0.6), (0, 1.3, 0), (0.25, 0.4, 0.25),
                                 (0.9, 1.0, 0.8, 0.8), 5.0, 0.06)
        # the FINALE starts when you reach the altar
        if self.finale is None and w.gate_unlocked and glm.length(w.heart_centre - p) < 9.5:
            self.finale = 0.0
            g.caption = None
            self.queue = []
            t = 1.0
            for line in FINALE_LINES:
                self.queue.append([t, line, 8.0])
                t = 0.4
        if self.finale is not None:
            self.finale += dt
            for c in g.creatures:                          # the Harvesters dare not come here
                c.respawning = max(c.respawning, 5.0)
        self._update_banners(dt)

    def take(self, n, f):
        g = self.game
        self.taken.add(n)
        g.flames_taken += 1
        g.particles.emit(f, 80, (0.15, 0.2, 0.15), (0, 0.6, 0), (1.6, 1.4, 1.6), (0.55, 0.8, 1.0, 1.0), 1.4, 0.07)
        g.sound("chime", 0.9)
        g.caption = None
        self.queue = [[0.6, TAKEN_LINES[n], 6.0]]
        if len(self.taken) < 2:
            g.say(f"A soul flame  ({len(self.taken)} / 2)", 3.0)
            self.queue.append([0.5, self.riddle_text(), 11.0])
        else:
            g.say("Far below, iron grinds against stone...", 4.0)
            self.world.gate_unlocked = True
            g.sound("gate", 0.7)
            self.queue.append([0.5, OPEN_LINE, 8.0])

    def waiting_for_choice(self):
        return self.finale is not None and not self.queue and self.game.caption is None and self.choice is None

    def choose(self, k):
        if self.waiting_for_choice() and k in ENDINGS:
            self.choice = k
            g = self.game
            g.ending_title, g.ending_text = ENDINGS[k]
            g.state = "ending"
            g.end_time = g.time
            g.fade = 1.0
            g.sound("chime" if k == 1 else "scream", 1.0)

    def _update_banners(self, dt):
        w = self.world
        if not self.banners or glm.length(w.banners[0][0] - self.game.player.pos) > 45:
            return
        t = self.game.time
        for (b, axis), cl in self.banners:
            body = np.eye(4)
            if axis == "x":                                            # on a wall facing -z
                anchors = np.array([[b.x - 1.1 + 2.2 * i / 7, b.y, b.z] for i in range(8)])
                body[:3, 3] = [b.x, 0.0, b.z + 5.0]                    # (a far-away 'body': no collisions)
                wind = (0.12 * math.sin(t * 0.6 + b.x), 0.0, -0.22 - 0.12 * math.sin(t * 0.7 + b.x))
            else:
                side = 1.0 if b.x > w.portrait.x else -1.0
                anchors = np.array([[b.x, b.y, b.z - 1.1 + 2.2 * i / 7] for i in range(8)])
                body[:3, 3] = [b.x + side * 5.0, 0.0, b.z]
                wind = (side * -0.25 + 0.15 * math.sin(t * 0.7 + b.z), 0.0, 0.2 * math.sin(t * 0.5))
            cl.step(min(dt, 0.033), anchors, wind, np.linalg.inv(body), body,
                    lambda y: (np.zeros_like(y), np.zeros_like(y)), w.height)

    # ---- drawing -------------------------------------------------------------------------
    def draw(self):
        g, w = self.game, self.world
        t = g.time
        # the portrait (our painting inside the Sketchfab frame)
        m = glm.rotate(T(w.portrait.x, w.portrait.y, w.portrait.z - 0.02 * w.portrait_scale), math.pi, UP)
        g.draw(self.quad, glm.scale(m, glm.vec3(w.portrait_scale)), self.portrait_tex, (1.0, 1.0, 1.0), (0.05, 0.04, 0.03))
        # the iron bars before the heart: they rise into the vault when opened
        a, b = HEART_DOOR
        e = w.gate
        lift = w.gate_open * 7.0
        g.draw(self.bars.parts[0][0], glm.scale(glm.rotate(T(e.x, lift, e.z), math.pi / 2, UP), glm.vec3(S)), "metal",
               (0.35, 0.33, 0.33), spec=0.5, shininess=40)
        # the soul flames
        for n, f in self.flames.items():
            if n in self.taken:
                continue
            fl = 1.0 + 0.12 * math.sin(t * 17 + len(n))
            g.draw(g.meshes["sphere"], glm.scale(T(f.x, f.y, f.z), glm.vec3(0.22, 0.46 * fl, 0.22)), "white",
                   (0, 0, 0), (1.1, 1.6, 2.4))
        # chains: from the altar's corners to the spirit's cage, holding it down
        for sx in (-1, 1):
            for sz in (-1, 1):
                base = w.heart_centre + glm.vec3(sx * 1.7, 1.1, sz * 0.9)
                top = w.stump + glm.vec3(sx * w.cage_r * 0.7, 3.4 if sz > 0 else 6.1, -w.cage_r * 0.72)
                self._rod(base, top, 0.06)
        # the banners (cloth)
        for _, cl in self.banners:
            if cl.pos is not None:
                g.draw(cl.upload(), glm.mat4(1.0), "wool", (0.3, 0.07, 0.06))

    def _rod(self, a, b, r):
        """Draw the unit cylinder (y from 0 to 1) stretched from point a to point b: a chain."""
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
        g.draw(g.meshes["cyl"], glm.scale(m, glm.vec3(r * 2, length, r * 2)), "metal", (0.1, 0.095, 0.09),
               spec=0.6, shininess=40)
