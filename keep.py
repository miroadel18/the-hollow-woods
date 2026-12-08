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

#  s THE GRAND STAIR (a real scanned room: Margam Castle's staircase, see _build_stair_hall)
#  g gate hall    c corridor    t THE GREAT HALL (throne)    b banquet hall    a archways
#  e Elinor's chapel    k gallery    d the dungeon    u the way down    h THE HEART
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
    "#bbb#tttttk########",
    "#bbbatttttaee######",
    "#bbb#ttttt#ee######",
    "#####ttttt#########",
    "#####ttttt#########",
    "#########c#########",
    "######ss#c#########",
    "######sscc#########",
    "#######g###########",
    "######ggg##########",
    "######ggg##########",
    "###################",
]
ROOM_NAMES = {"g": "the gate hall", "s": "the grand stair", "c": "the corridor", "t": "the great hall", "b": "the banquet hall",
              "a": "an archway", "e": "Elinor's chapel", "k": "the gallery", "d": "the dungeon",
              "u": "the way down", "h": "the heart"}
HEART_DOOR = ((4, 2), (3, 2))           # the doorway into the heart: barred until both flames are taken

# ---- the greater spirit's lines (old English: it is very old) ------------------------
INTRO_LINES = [
    "Thou art within the walls of Blackmere now. I feel thee near, as a root feeleth the rain.",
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
class KeepWorld(World):
    MATERIALS = dict(World.MATERIALS)
    MATERIALS["ceiling"] = ("bricks", (0.25, 0.23, 0.22), 0.05, 8, {"on_minimap": False})

    def __init__(self, cfg, textures):
        self.cfg, self.tex = cfg, dict(textures)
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
        g = sorted(k for k, v in self.cells.items() if v == "g")
        self.spawn = self.centre(g[-1][0], (g[0][1] + g[-1][1]) // 2)
        a, b = HEART_DOOR
        self.gate = (self.centre(*a) + self.centre(*b)) * 0.5      # the barred doorway into the heart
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
            if room == "s":                       # the grand stair is ONE scanned model (no kit pieces)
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
        """A torch on the wall of cell (r, c) on side n (x, z): the kit's bracket + a light."""
        p = self.centre(r, c)
        e = p + glm.vec3(n[0], 0, n[1]) * (CELL / 2 - 0.7)
        m = self._prop("kit/torch", glm.vec3(e.x, up, e.z), yaw_for(n), 1.4)
        tip = glm.vec3(m * glm.vec4(-0.38, 1.95, 0, 1))
        self.torches.append(tip)
        self.point_lights.append(("walltorch", tip))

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
        # ---- the gate hall: the great doors you came in by ----------------------------------
        g0 = C(19, 7)
        self._prop("k_gateway", g0 + glm.vec3(0, 0, -H2 + 1.6), 0.0, 1.5, tint=(0.7, 0.68, 0.66))
        for r in (18, 19):
            self._wall_torch(r, 6, (-1, 0))
            self._wall_torch(r, 8, (1, 0))
        for sx in (-1, 1):
            q = C(18, 7) + glm.vec3(sx * 5.0, 0, 1.0)
            self._prop("k_brazier", q, 0.0, 1.3, block=0.9)
            self.fires.append(q + glm.vec3(0, 1.45, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.0, 0)))
        self._web(C(19, 6) + glm.vec3(-2.5, 6.5, -2.5), 0.8)
        # ---- the grand stair -------------------------------------------------------------
        self._build_stair_hall()
        # ---- the corridor ---------------------------------------------------------------
        self._wall_torch(14, 9, (1, 0))
        self._wall_torch(14, 9, (-1, 0))
        self._wall_torch(16, 8, (0, -1))
        # ---- THE GREAT HALL: pillars, a red carpet, the throne on its dais, the portrait ----
        top = C(9, 7)
        north = top.z + H2
        dais = glm.vec3(top.x, 0, north - 3.6)
        for k, (w, d) in enumerate(((13.0, 7.0), (9.0, 5.2), (5.5, 3.6))):        # three broad steps up
            self.add("bricks", M.transform(M.box(w, 0.35, d, uv_scale=0.35), T(dais.x, 0.175 + 0.35 * k, dais.z + 0.7 * k)))
        self.boxes.append((dais.x - 6.5, dais.x + 6.5, dais.z - 3.5, north))
        self.throne = glm.vec3(dais.x, 1.05, dais.z + 1.6)
        self._prop("k_throne", self.throne, math.pi, 1.4, tint=(0.55, 0.5, 0.5))
        for sx in (-1, 1):                                 # braziers burn beside the throne
            q = glm.vec3(dais.x + sx * 5.0, 0.0, dais.z - 1.0)
            self._prop("k_brazier", q, 0.0, 1.3, block=0.9)
            self.fires.append(q + glm.vec3(0, 1.45, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.0, 0)))
        self.portrait_scale = 1.7
        self.portrait = glm.vec3(top.x, 6.4, north - 1.25)
        self._prop("k_frame", glm.vec3(self.portrait.x, self.portrait.y - 0.8 * self.portrait_scale, self.portrait.z),
                   math.pi, self.portrait_scale, tint=(0.8, 0.75, 0.6))
        self.point_lights.append(("candle", glm.vec3(top.x, 4.6, north - 3.0)))          # light on the portrait
        self.add("cloth_red", M.transform(M.box(3.2, 0.04, (13 - 9) * CELL + 2.0),       # the long red carpet
                                          T(top.x, 0.02, (C(13, 7).z + dais.z - 3.5) / 2)))
        for r in (10, 11, 12):                                                           # the pillars of the nave
            z = C(r, 7).z - H2
            for sx in (-1, 1):
                self._pillar(top.x + sx * CELL * 0.75, z)
        self._chandelier(glm.vec3(top.x, 5.6, C(11, 7).z - H2))
        self._chandelier(glm.vec3(top.x, 5.6, C(13, 7).z))
        for r in (10, 11, 12, 13):
            self._wall_torch(r, 5, (-1, 0))
            self._wall_torch(r, 9, (1, 0))
        for k, q in enumerate((C(9, 5) + glm.vec3(-2.8, 7.2, 2.8), C(9, 9) + glm.vec3(2.8, 7.2, 2.8),
                               C(13, 9) + glm.vec3(2.8, 7.0, -2.8), C(13, 5) + glm.vec3(-2.8, 7.0, -2.8))):
            self._web(q, k * 1.7 + 0.6, k)
        west, east = C(10, 5).x - H2 + 1.2, C(10, 9).x + H2 - 1.2
        self.banners = [glm.vec3(west, 8.4, C(11, 5).z), glm.vec3(east, 8.4, C(11, 9).z),
                        glm.vec3(west, 8.4, C(13, 5).z), glm.vec3(east, 8.4, C(13, 9).z)]
        # ---- the banquet hall: a long table laid for no one --------------------------------
        bc = C(10, 2)
        self.add("old_wood", M.transform(M.box(2.6, 0.22, 13.0, uv_scale=0.5), T(bc.x, 1.15, bc.z)))
        for sx in (-1, 1):
            for sz in (-5.8, -2.0, 2.0, 5.8):
                self.add("old_wood", M.transform(M.box(0.25, 1.05, 0.25), T(bc.x + sx * 1.05, 0.52, bc.z + sz)))
            self.add("old_wood", M.transform(M.box(0.7, 0.12, 12.0, uv_scale=0.5), T(bc.x + sx * 2.1, 0.6, bc.z)))   # benches
            for sz in (-5.0, 0.0, 5.0):
                self.add("old_wood", M.transform(M.box(0.6, 0.6, 0.2), T(bc.x + sx * 2.1, 0.3, bc.z + sz)))
        self.boxes.append((bc.x - 2.5, bc.x + 2.5, bc.z - 6.6, bc.z + 6.6))
        for sz in (-4.5, 0.5, 4.5):
            self._prop("k_candles", glm.vec3(bc.x, 1.26, bc.z + sz), float(rng.uniform(0, 6.28)))
            self.point_lights.append(("candle", glm.vec3(bc.x, 1.8, bc.z + sz)))
        self._chandelier(glm.vec3(bc.x, 5.8, bc.z), 1.6)
        for r in (9, 11):
            self._wall_torch(r, 1, (-1, 0))
        self._web(C(9, 1) + glm.vec3(-2.6, 6.8, 2.6), 2.0, 1)
        # ---- the archways ---------------------------------------------------------------
        self._wall_torch(10, 4, (0, 1))
        self._wall_torch(10, 10, (0, -1))
        # ---- Elinor's chapel: her tomb under candles ----------------------------------------
        ec = (C(10, 11) + C(11, 12)) * 0.5
        self.tomb = ec + glm.vec3(0.8, 0, 0)
        self._prop("k_tomb", self.tomb, math.pi / 2, 1.25, tint=(0.72, 0.72, 0.74), block=1.8)
        for q in (glm.vec3(-1.6, 0, 2.2), glm.vec3(-1.6, 0, -2.2), glm.vec3(3.4, 0, 0)):
            self._prop("k_candles", self.tomb + q, float(rng.uniform(0, 6.28)))
            self.point_lights.append(("candle", self.tomb + q + glm.vec3(0, 0.55, 0)))
        self._web(C(10, 12) + glm.vec3(2.6, 6.5, 2.6), 0.3, 2)
        # ---- the gallery up to the dungeon -----------------------------------------------
        for r in (7, 8):
            self._wall_torch(r, 10, (1, 0))
        # ---- the dungeon: cells with bars, Wren behind them ---------------------------------
        dc = (C(5, 9) + C(6, 10)) * 0.5
        k = 1.2
        self._prop("k_cells", dc, math.pi / 2, k, tint=(0.75, 0.72, 0.7))        # the cells along the north wall
        self.boxes.append((dc.x - 5.4 * k, dc.x + 5.4 * k, dc.z + 1.05 * k, dc.z + 3.6 * k))     # their wall + bars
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
        self.roots = self._build_roots(hc)
        self.spirit = hc + glm.vec3(0, 3.6, 0)
        self.point_lights.insert(0, ("spirit", self.spirit))          # the spirit's own pale light
        for q in (C(13, 5) + glm.vec3(-1.5, 0, 1.5), C(11, 1) + glm.vec3(-1.5, 0, 1.5), C(8, 10),
                  C(11, 12), C(6, 5), C(16, 9) + glm.vec3(2.0, 0, 1.0)):
            self.items.append(Item("battery", glm.vec3(q.x, 0.0, q.z)))           # lantern oil
        self.heart_centre = hc

    def _build_stair_hall(self):
        """THE GRAND STAIR: a real room - Margam Castle's gothic staircase, laser-scanned
        (Sketchfab, CC-BY Greenhatch Group), reduced in Blender to 170k triangles with two
        doorways cut through its walls (tools/blender/prep_model.py).  Its daylight colours
        are darkened by a tint; the braziers, a chandelier and the lantern light it.
        WHERE YOU CAN STAND comes from assets/k_stair/floors.npz (tools/blender/bake_floors.py):
        for every 25 cm column, the heights of the floors, treads and galleries in it."""
        C = self.centre
        self.hall = (C(15, 6) + C(16, 7)) * 0.5
        H = self.hall
        # the model's +x (where the stair climbs) points north (+z): game (x, z) = H + (model y, model x)
        self._prop("k_stair", H, -math.pi / 2, 1.0, tint=(0.2, 0.185, 0.17))
        d = np.load(os.path.join(models.ASSETS, "k_stair", "floors.npz"))
        self.hall_F, self.hall_x0, self.hall_step = d["floors"], float(d["x0"]), float(d["step"])
        # a dark slab under it (the minimap; nothing shows through the doorway cuts)
        self.add("bricks", M.transform(M.box(2 * CELL, 0.3, 2 * CELL, uv_scale=0.25), T(H.x, -0.2, H.z)))
        at = lambda mx, my, up=0.0: glm.vec3(H.x + my, self.hall_floor_at(H.x + my, H.z + mx, up + 0.5), H.z + mx)
        for my in (-2.0, 2.0):                             # braziers flanking the foot of the stair
            q = at(-4.2, my)                               # (clear of the doorway's path)
            self._prop("k_brazier", q, 0.0, 1.3, block=0.9)
            self.fires.append(q + glm.vec3(0, 1.45, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 2.0, 0)))
        for my in (-4.5, 4.5):                             # and up on the gallery
            q = at(6.0, my, 4.5)
            self._prop("k_brazier", q, 0.0, 1.1)
            self.fires.append(q + glm.vec3(0, 1.25, 0))
            self.point_lights.append(("fire", q + glm.vec3(0, 1.8, 0)))
        ch = glm.vec3(H.x + 0.5, 9.5, H.z + 0.5)            # a chandelier hangs in the stairwell
        self._prop("k_chandelier", ch, 0.0, 2.0, tint=(0.6, 0.55, 0.5))
        self.add("iron", M.segment(ch + glm.vec3(0, 2.6, 0), glm.vec3(ch.x, 17.5, ch.z), 0.05, 0.05, 5))
        self.point_lights.append(("chandelier", ch + glm.vec3(0, 0.6, 0)))
        q = at(6.5, 0.0, 4.5)
        self.items.append(Item("battery", q))               # lantern oil, for those who climb

    def in_hall(self, x, z):
        return self.cells.get(self.cell_of(x, z)) == "s"

    def hall_floors(self, x, z):
        """The floor heights (sorted, low to high) in the 25 cm column under (x, z)."""
        H = self.hall
        for dx, dz in ((4.0, -8.0), (8.0, -4.0)):            # the two doorways cut through its walls
            ex, ez = x - (H.x + dx), z - (H.z + dz)
            along, across = (abs(ex), abs(ez)) if dz else (abs(ez), abs(ex))
            if along < 1.3 and across < 1.7:
                return [0.0]
        i = int(round((z - self.hall.z - self.hall_x0) / self.hall_step))      # model x = game z
        j = int(round((x - self.hall.x - self.hall_x0) / self.hall_step))      # model y = game x
        n = self.hall_F.shape[0]
        if not (0 <= i < n and 0 <= j < n):
            return []
        col = self.hall_F[i, j]
        return [float(f) for f in col if f == f]

    def hall_floor_at(self, x, z, y):
        """The floor you stand on at (x, z) when you were at height y: the highest one you
        can reach (at most a stair-step above you)."""
        fl = self.hall_floors(x, z)
        below = [f for f in fl if f <= y + 0.6]
        return max(below) if below else (min(fl) if fl else 0.0)

    def step_ok(self, old, new):
        """Inside the grand stair: may the wraith move from old to new?  Only if there is a
        floor there within a step up (0.6 m) or a short drop (1.3 m) - balustrades, pillars,
        the stair's sides and the scanned walls all stop you."""
        if not self.in_hall(new.x, new.z):
            return True
        d = glm.vec3(new.x - old.x, 0, new.z - old.z)
        probes = [new]
        if glm.length(d) > 1e-5:
            probes.append(new + glm.normalize(d) * 0.3)
        for q in probes:
            if not any(old.y - 1.3 <= f <= old.y + 0.6 for f in self.hall_floors(q.x, q.z)):
                return False
        return True

    def _build_roots(self, hc):
        """THE GREATER SPIRIT has no body: it is the OLD WOOD itself.  Its roots break
        through the walls and the vault of the heart and reach for the altar, where iron
        chains hold them down.  Built by RECURSION (each root splits into thinner ones),
        like the bare trees outside.  Returned as one mesh: it glows, so it is drawn by
        KeepGame with a pulsing light."""
        rng = self.rng
        geos = []

        def grow(a, d, r, depth):
            """One root: a CHAIN of short, slightly bent pieces (so it twists like wood),
            thinning as it goes; then it splits into two thinner roots."""
            if depth == 0 or r < 0.03:
                return
            steps = int(rng.integers(4, 7))
            for _ in range(steps):
                d = glm.normalize(d + glm.vec3(rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.15), rng.uniform(-0.35, 0.35)))
                length = rng.uniform(0.6, 1.2)
                b = a + d * length
                r2 = r * rng.uniform(0.86, 0.95)
                geos.append(M.segment(a, b, r * 1.05, r2, 7, length))
                if rng.random() < 0.25:                                   # a knot
                    geos.append(M.transform(M.sphere(r * 1.25, 7, 5), T(a.x, a.y, a.z)))
                a, r = b, r2
            for _ in range(2 if depth > 1 else int(rng.integers(1, 3))):
                grow(a, d, r * rng.uniform(0.55, 0.75), depth - 1)

        top = hc + glm.vec3(0, 1.4, 0)
        for k in range(10):                              # big roots from high on the walls / the vault
            ang = k * 2 * math.pi / 10 + rng.uniform(-0.2, 0.2)
            start = hc + glm.vec3(math.cos(ang) * 11.0, rng.uniform(5.0, 8.5), math.sin(ang) * 11.0)
            d = glm.normalize(top - start)
            grow(start, d, rng.uniform(0.35, 0.5), 4)
        for k in range(6):                               # and down from the vault straight above
            start = hc + glm.vec3(rng.uniform(-4, 4), WALL_H, rng.uniform(-4, 4))
            grow(start, glm.vec3(0, -1, 0), rng.uniform(0.25, 0.38), 3)
        return M.Mesh(M.merge(geos))

    # ---- what the game asks a world for -------------------------------------
    def height(self, x, z):
        return np.zeros_like(np.asarray(x, float))

    def ground(self, x, z):
        return 0.0 * x

    def walk_height(self, x, z, y=None):
        if self.in_hall(x, z):                                   # the grand stair: treads and galleries
            return self.hall_floor_at(x, z, 0.0 if y is None else y)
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
                if other is None or other == room or {(r, c), (r + dr, c + dc)} == set(HEART_DOOR):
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
        """The camera may not go into the rock, past a wall, or up into the vault."""
        pts = np.asarray(pts, float)
        out = np.zeros(len(pts), bool)
        for k, (x, y, z) in enumerate(pts):
            if y > (17.0 if self.in_hall(x, z) else WALL_H - 1.4):     # (the stair hall is 19 m high)
                out[k] = True
                continue
            r, c = self.cell_of(x, z)
            if (r, c) not in self.cells:
                out[k] = True
                continue
            q = self.centre(r, c)
            lim = CELL / 2 - 0.9
            if ((x - q.x > lim and (r, c + 1) not in self.cells) or (q.x - x > lim and (r, c - 1) not in self.cells)
                    or (z - q.z > lim and (r - 1, c) not in self.cells) or (q.z - z > lim and (r + 1, c) not in self.cells)):
                out[k] = True
        return out


# ======================================================================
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
        self.flames = {"elinor": w.tomb + glm.vec3(0, 1.75, 0), "wren": w.wren + glm.vec3(0, 1.3, 0)}
        self.taken = set()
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
            g.sound("whisper", 0.35)

    # ---- per frame ------------------------------------------------------------------
    def update(self, dt):
        g, w = self.game, self.world
        p = g.player.pos
        self._speak(dt)
        for tip in w.torches:                              # the wall torches burn
            if glm.length(tip - p) < 22 and g.rng.random() < dt * 22:
                g.particles.emit(tip, 1, (0.04, 0.02, 0.04), (0, 1.0, 0), (0.12, 0.25, 0.12),
                                 (1.0, 0.42 + 0.15 * g.rng.random(), 0.08, 0.6), 0.4, 0.12)
        wf = self.flames["wren"]
        if "wren" not in self.taken and math.hypot(wf.x - p.x, wf.z - p.z) < 5.0:
            to = glm.vec3(p.x, wf.y, p.z) - wf                     # Wren's flame drifts out to you, through the bars
            self.flames["wren"] = wf + to * min(1.0, dt * 0.8)
        for n, f in list(self.flames.items()):
            if n in self.taken:
                continue
            if g.rng.random() < dt * 30:
                g.particles.emit(f, 1, (0.06, 0.04, 0.06), (0, 0.9, 0), (0.15, 0.3, 0.15),
                                 (0.5, 0.75, 1.0, 0.9), 0.7, 0.16)
            if math.hypot(f.x - p.x, f.z - p.z) < self.REACH:
                self.take(n, f)
        if w.gate_unlocked:
            w.gate_open = min(1.0, w.gate_open + dt * 0.4)
        # the spirit: motes of pale light drift up from the roots
        if glm.length(w.heart_centre - p) < 30 and g.rng.random() < dt * 25:
            q = w.heart_centre + glm.vec3(g.rng.uniform(-6, 6), g.rng.uniform(0.2, 3.5), g.rng.uniform(-6, 6))
            g.particles.emit(q, 1, (0.2, 0.2, 0.2), (0, 0.35, 0), (0.15, 0.2, 0.15), (0.75, 0.95, 0.7, 0.6), 2.5, 0.05)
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
        if not self.banners or glm.length(w.banners[0] - self.game.player.pos) > 40:
            return
        t = self.game.time
        for b, cl in self.banners:
            side = 1.0 if b.x > w.portrait.x else -1.0
            anchors = np.array([[b.x, b.y, b.z - 1.1 + 2.2 * i / 7] for i in range(8)])
            body = np.eye(4)
            body[:3, 3] = [b.x + side * 5.0, 0.0, b.z]                 # (a far-away 'body': no collisions)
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
        # the spirit's roots: dark wood with a slow, pale breath of light inside
        pulse = 0.55 + 0.45 * math.sin(t * 1.3) ** 2
        if self.finale is not None:
            pulse += 0.6 * min(1.0, self.finale / 6.0)
        g.draw(w.roots, glm.mat4(1.0), "dead_bark", (0.22, 0.21, 0.2), (0.07 * pulse, 0.13 * pulse, 0.08 * pulse),
               spec=0.25, shininess=16)
        # the spirit's CORE: a slow-breathing pale light above the altar (it has no body)
        breath = 0.7 + 0.3 * math.sin(t * 1.1)
        if self.finale is not None:
            breath *= 1.0 + 0.8 * min(1.0, self.finale / 6.0)
        c = w.spirit
        for k, (sz, a) in enumerate(((0.55, 1.0), (0.32, 1.6))):
            g.draw(g.meshes["sphere"], glm.scale(T(c.x, c.y + 0.1 * math.sin(t * 0.8), c.z), glm.vec3(sz * breath)),
                   "white", (0, 0, 0), (0.9 * a * breath, 1.2 * a * breath, 0.95 * a * breath))
        # chains: from the altar's corners up to the roots, holding them down
        for sx in (-1, 1):
            for sz in (-1, 1):
                base = w.heart_centre + glm.vec3(sx * 1.7, 1.1, sz * 0.9)
                top = w.heart_centre + glm.vec3(sx * 3.6, 6.5, sz * 3.3)
                self._rod(base, top, 0.06)
        # the banners (cloth)
        for b, cl in self.banners:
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
        g.draw(g.meshes["cyl"], glm.scale(m, glm.vec3(r * 2, length, r * 2)), "metal", (0.28, 0.27, 0.27),
               spec=0.6, shininess=40)
