"""THE HOLLOW WOODS - a third-person horror game in modern OpenGL (3.3 core).

Run:   python3 main.py
Keys:  W A S D move      MOUSE look        SHIFT run       F flashlight on/off
       E read a note     V first/third person   SCROLL zoom camera
       B volumetric beam on/off (if your computer is slow)
       ESC / P pause     ENTER continue

Course topics used (see README.md for the full list):
    transformations + hierarchical modelling   characters.py
    viewing / projection (perspective + ortho)   camera.py, minimap below
    Phong lighting: directional, spot, point     shaders/lighting.glsl
    textures (procedural), wrapping, mipmaps     textures.py, glutils.py
    blending: transparency, additive particles   particles.py, water, creature, HUD
    viewports + scissor test (minimap)           Game.render_minimap()
    fog                                          shaders/lighting.glsl
"""
import math
import os
import sys

import OpenGL
OpenGL.ERROR_CHECKING = "--debug" in sys.argv     # checking every GL call is slow in Python

import glfw
import glm
import numpy as np
from OpenGL import GL

import meshes as M
from camera import ThirdPersonCamera
from characters import Character, Creature, Dragon, Part, Player, Wraith
from glutils import Shader, create_window
from hud import HUD
from icons import MapIcons
import mere
import keep
from levels import ENDING, INTRO, LEVELS, TITLE
from particles import ParticleSystem
from postfx import PostFX
from shadows import LanternShadow, SHADOW_UNIT
from snow import Snowfall
from ride import Ride, RideWorld
from scares import Scares, shadow_matrix
from textures import load_all
from world import World

IDENTITY = glm.mat4(1.0)
ROMAN = ["I", "II", "III", "IV", "V"]
FLAME_JUMP = 16.0       # seconds a soul flame stays on one stand before it jumps
FLAME_WAIT = 15.0       # ...but it waits while the player is closer than this (metres)
FLAME_FLEE = 9.0        # come this close and the flame flees
FLEE_SPEED = 7.8        # faster than walking (5.2), a little slower than running (9)
FLEE_TIRES = 4.5        # seconds of fleeing before it slows down

# where the sun hides behind the clouds in sky_overcast.png (u = 0.62, 0.30 down from the top)
_PHI, _THETA = 0.30 * math.pi, 0.62 * 2 * math.pi
MOON_DIR = glm.normalize(glm.vec3(math.sin(_PHI) * math.cos(_THETA), math.cos(_PHI),
                                  math.sin(_PHI) * math.sin(_THETA)))


def build_key_geometry():
    """An old iron key: a ring of small boxes, a shaft and two teeth."""
    parts = []
    for i in range(14):
        a = i / 14 * 2 * math.pi
        m = glm.translate(IDENTITY, glm.vec3(math.cos(a) * 0.17, 0.42 + math.sin(a) * 0.17, 0))
        m = glm.rotate(m, a, glm.vec3(0, 0, 1))
        parts.append(M.transform(M.box(0.06, 0.09, 0.06), m))
    parts.append(M.transform(M.box(0.06, 0.6, 0.06), glm.translate(IDENTITY, glm.vec3(0, -0.05, 0))))
    for y in (-0.3, -0.18):
        parts.append(M.transform(M.box(0.16, 0.06, 0.05), glm.translate(IDENTITY, glm.vec3(0.08, y, 0))))
    return M.merge(parts)


class Game:
    def __init__(self, window, selftest=False):
        self.window = window
        self.selftest = selftest
        print("Loading textures...")
        self.tex = load_all()
        self.scene = Shader("scene.vs", "scene.fs")
        self.sky = Shader("sky.vs", "sky.fs")
        self.pshader = Shader("particle.vs", "particle.fs")
        self.hud = HUD(self.tex)
        import models
        self.flask_model = models.get("oil_flask", self.tex["white"], keep_origin=True)
        self.map_icons = MapIcons()
        self.meshes = {
            "box": M.Mesh(M.box()),
            "sphere": M.Mesh(M.sphere(0.5, 16, 12)),
            "cyl": M.Mesh(M.cylinder(0.5, 0.5, 1.0, 12)),
            "cone": M.Mesh(M.cone(0.5, 1.0, 12)),
            "key": M.Mesh(build_key_geometry()),
            "paper": M.Mesh(M.box(0.36, 0.012, 0.46)),
            # body parts: pill shapes hanging down from their joint
            "cap_thigh": M.Mesh(M.capsule(0.09, 0.48)),
            "cap_shin": M.Mesh(M.capsule(0.075, 0.47)),
            "cap_upper": M.Mesh(M.capsule(0.065, 0.31)),
            "cap_fore": M.Mesh(M.capsule(0.056, 0.29)),
            "cap_cuff": M.Mesh(M.capsule(0.062, 0.09)),
            # the wraith: a cone-shaped cloak and wide sleeves
            "cloak": M.Mesh(M.cylinder(0.42, 0.21, 1.0, 20, caps=False)),
            "cap_sleeve": M.Mesh(M.capsule(0.085, 0.34)),
            "cap_sleeve2": M.Mesh(M.capsule(0.095, 0.36)),
            "skirt": M.Mesh(M.cylinder(0.3, 0.2, 1.0, 18, caps=False)),
            "torso": M.Mesh(M.cylinder(0.42, 0.5, 1.0, 16)),
            # dragon wings (flat polygons)
            # inner membrane: from the shoulder out to the wrist and back to the hip
            "wing_in": M.Mesh(M.flat_poly([(0, 0.6), (1, 0.45), (1, -0.6), (0.8, -1.3), (0.55, -1.55),
                                           (0.3, -1.95), (0, -2.4)])),
            # outer membrane: between the finger bones, with a ragged scalloped trailing edge
            "wing_out": M.Mesh(M.flat_poly([(0, 0.45), (0.55, 0.38), (1, 0.15), (0.92, -0.25), (0.78, -0.42),
                                            (0.7, -0.85), (0.52, -0.95), (0.42, -1.35), (0.25, -1.3),
                                            (0.12, -1.55), (0, -1.0)])),
        }
        Dragon.load_meshes(self.tex["white"])
        Wraith.load_meshes(self.tex["white"])
        Creature.load_meshes(self.tex["white"])
        self.post = PostFX()
        self.shadow = LanternShadow(size=1024, far=8.5)
        self.snowfall = Snowfall()
        self.audio = None
        if not selftest:                    # sound (sounds.py); the game still runs without it
            try:
                from sounds import Audio
                self.audio = Audio()
            except Exception as e:          # no sound device or pygame missing
                print("Sound is off:", e)
        self.whisper_timer = 6.0
        # the GREATER SPIRIT you can talk to (spirit.py: Claude + Whisper + a macOS voice);
        # made once, so the conversation carries on from chapter to chapter
        self.spirit = None
        if not selftest:
            try:
                from spirit import Spirit
                self.spirit = Spirit(self)
            except Exception as e:
                print("The spirit cannot speak:", e)
        self.typing = ""                # what you are writing to the spirit (state "talk")
        self.t_down = None              # when T was pressed (tap = riddle again, hold = speak)
        self.spirit_said = []           # the spirit's sentences waiting to be shown
        self.player_parts = []
        self.render_scale = 0.75        # 3D scene resolution compared to the window ([ and ] change it)
        self.show_info = False
        self.fps = 0.0
        self.cpu_ms = 0.0
        self._fps_frames = 0
        self._fps_time = 0.0
        self.sky_mesh = M.Mesh(M.sphere(1.0, 48, 24))
        self.rng = np.random.default_rng()

        self.state = "title"
        self.level_index = 0
        self.rewards = set()
        self.notes_read_total = 0
        self.keys_total = 0
        self.run_start = 0.0
        self.time = 0.0
        self.beam_enabled = True
        self.fade = 1.0                 # black overlay, fades away
        self.fade_target = 0.0
        self.messages = []
        self.note_text = None
        self.mouse_dx = self.mouse_dy = 0.0
        self.held = set()               # keys held down (from the key events)
        self.stuck_time = 0.0
        self.last_cursor = None
        self.caught_flash = 0.0
        self.end_time = 0.0
        self.danger = 0.0
        self.flicker = 1.0

        self.load_level(0)
        if not selftest:
            glfw.set_key_callback(window, self.on_key)
            glfw.set_char_callback(window, self.on_char)
            glfw.set_window_focus_callback(window, self.on_focus)
            glfw.set_cursor_pos_callback(window, self.on_cursor)
            glfw.set_scroll_callback(window, self.on_scroll)
            glfw.set_mouse_button_callback(window, self.on_mouse_button)
            if glfw.raw_mouse_motion_supported():
                glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.TRUE)

    # ==================================================================
    # levels
    # ==================================================================
    def load_level(self, index):
        self.level_index = index
        self.cfg = cfg = LEVELS[index]
        print(f"Building {cfg['name']} - {cfg['subtitle']}...")
        if cfg.get("layout") == "ride":
            self.world = RideWorld(cfg, self.tex)
        elif cfg.get("layout") == "keep":
            self.world = keep.KeepWorld(cfg, self.tex)          # Chapter III: inside the castle
        else:
            self.world = World(cfg, self.tex)
        w = self.world
        self.player = Player(glm.vec3(w.spawn.x, w.walk_height(w.spawn.x, w.spawn.z), w.spawn.z))
        self.player.world = w
        self.camera = ThirdPersonCamera()
        self.creatures = []
        for i in range(cfg["creatures"]):
            c = Creature(w.spawn, cfg["creature_speed"] + 0.3 * i)
            c.teleport_far(self.player, w, self.rng)
            c.delay = 14.0 + 10.0 * i       # a short calm before it starts hunting
            self.creatures.append(c)
        for i in range(cfg.get("chasers", 0)):   # CHASERS: appear far away, then fly at you - run!
            c = Creature(w.spawn, 4.0)
            c.chaser = True
            c.teleport_far(self.player, w, self.rng)
            c.delay = 35.0 + 25.0 * i
            self.creatures.append(c)
        self.adam = None
        # ---- soul flames: 'need' of the flame sticks burn at a time; each flame
        # jumps to another stick every 10 seconds (unless you are already close)
        self.flames_needed = cfg["keys"]
        self.flames_taken = 0
        self.spent = set()                  # sticks whose flame was taken (dark for good)
        order = list(self.rng.permutation(len(w.sticks)))
        far = [i for i in order if glm.length(w.sticks[i] - w.spawn) > 15] + \
              [i for i in order if glm.length(w.sticks[i] - w.spawn) <= 15]
        self.lit = far[:self.flames_needed]
        self.flame_timer = {i: FLAME_JUMP + k * 4.0 for k, i in enumerate(self.lit)}
        # each lit flame: resting on its stand, FLEEING from the player, or flying back to a stand
        self.flame_state = {i: "rest" for i in self.lit}
        self.flame_at = {i: self.stick_top(i) for i in self.lit}     # where the flame is right now
        self.flame_flee_time = {}
        self.flame_target = {}
        c = w.castle_center
        self.dragons = [] if cfg.get("layout") == "keep" else \
            [Dragon(c, 70, 25, 14, 0.0, 1.0), Dragon(c, 95, 40, -11, 2.5, 0.8)]
        self.particles = ParticleSystem(self.rng)
        self.particles.set_fireflies(cfg["fireflies"], cfg["firefly_color"], self.player.pos, w)
        self.keys_found = 0
        self.level_time = 0.0
        self.scares = Scares(self)
        # Chapter II: three seals found by the greater spirit's riddles (mere.py)
        self.mere = mere.Seals(self) if cfg.get("layout") == "frozen_mere" else None
        self.keep = keep.KeepGame(self) if cfg.get("layout") == "keep" else None
        self.ending_title, self.ending_text = "The curse is broken.", ENDING
        self.fog_mult, self.frost, self.blobs, self.caption = 1.0, 0.0, [], None
        self.surge_dark = 1.0                                # (the ride sets its own, darker)
        self.caption_total = 7.0
        self.camera.fov = 60.0
        self.ride = Ride(self) if cfg.get("layout") == "ride" else None
        # Python's garbage collector: clean up once now, then FREEZE everything the chapter
        # just built, so later collections only look at new objects (no long pauses while playing)
        import gc
        gc.collect()
        gc.freeze()
        # ---- FOG SURGE: in some chapters (chosen at random) a thick, dark fog
        # rolls in now and then.  The lantern (and its oil) matter much more then.
        self.surge = 0.0                    # 0 = normal weather, 1 = full surge (smoothed)
        self.surge_target = 0.0
        self.surge_clock = 0.0
        self.surge_end = None
        chance = cfg.get("fog_surge_chance", 0.6)
        self.surge_next = float(self.rng.uniform(45, 120)) if self.rng.random() < chance else None
        self.compute_env()
        self.warm_up()
        self.messages = []
        gc.collect()                        # the warm-up's leftovers, before play starts

    def stick_top(self, i):
        return self.world.sticks[i] + glm.vec3(0.03, 2.05, 0)

    def flame_pos(self, i):
        return self.flame_at.get(i, self.stick_top(i))

    def update_flames(self, dt):
        """Soul flames.  A flame RESTS on its stand; every FLAME_JUMP seconds it jumps
        to another stand (unless the player is within FLAME_WAIT m).  When the player
        comes close it FLEES: it leaps off and flies away through the trees, a little
        faster than walking, so you have to run.  After a few seconds it tires and slows
        down, and you can catch it.  Lose it (far behind) and it flies back to a stand."""
        w, p = self.world, self.player
        for i in list(self.lit):
            fp = self.flame_pos(i)
            dist = math.hypot(fp.x - p.pos.x, fp.z - p.pos.z)
            if dist < 1.8:                                              # caught it!
                self.take_flame(i, fp)
                continue
            state = self.flame_state[i]
            if state == "rest":
                if dist < FLAME_FLEE:
                    self.flame_state[i] = "flee"
                    self.flame_flee_time[i] = 0.0
                    self.particles.emit(fp, 40, (0.1, 0.1, 0.1), (0, 2.0, 0), (1.5, 1.0, 1.5),
                                        (0.55, 0.8, 1.0, 1.0), 0.9, 0.07)
                    self.say("The flame flees from you - chase it!", 2.5)
                    self.sound("flee", 0.8, fp)
                    continue
                self.jump_timer(i, dt, fp)
            elif state == "flee":
                self.flee_step(i, dt, fp, dist)
            else:                                                       # "return": fly back to a stand
                target = self.stick_top(self.flame_target[i])
                to = target - fp
                d = glm.length(to)
                if d < 0.3:
                    self.land_flame(i, self.flame_target[i])
                else:
                    self.flame_at[i] = fp + to / d * min(d, 8.0 * dt)
        # the flames flicker upwards (particles); fleeing ones leave a trail of sparks
        for i in self.lit:
            fleeing = self.flame_state.get(i) != "rest"
            if self.rng.random() < dt * (60 if fleeing else 30):
                self.particles.emit(self.flame_pos(i), 1, (0.06, 0.04, 0.06), (0, 0.9, 0), (0.15, 0.3, 0.15),
                                    (0.5, 0.75, 1.0, 0.9), 1.2 if fleeing else 0.7, 0.16 if not fleeing else 0.12)

    def take_flame(self, i, fp):
        w = self.world
        self.lit.remove(i)
        self.spent.add(i)
        for d in (self.flame_state, self.flame_at, self.flame_flee_time, self.flame_target, self.flame_timer):
            d.pop(i, None)
        self.flames_taken += 1
        self.particles.emit(fp, 70, (0.15, 0.2, 0.15), (0, 0.6, 0), (1.6, 1.4, 1.6),
                            (0.55, 0.8, 1.0, 1.0), 1.4, 0.07)
        self.sound("chime", 0.8)
        if self.flames_taken < self.flames_needed:
            self.say(f"You took a soul flame  ({self.flames_taken} / {self.flames_needed})")
        else:
            self.say("All the flames are yours. Somewhere ahead, a gate groans open...", 5)
            w.gate_unlocked = True
            self.sound("gate", 0.6)

    def free_sticks(self, near, min_dist=10.0):
        w = self.world
        return [k for k in range(len(w.sticks)) if k not in self.spent and k not in self.lit
                and glm.length(w.sticks[k] - near) > min_dist]

    def land_flame(self, i, j):
        """Flame i (owned by stick i) settles on stick j."""
        idx = self.lit.index(i)
        for d in (self.flame_state, self.flame_at, self.flame_flee_time, self.flame_target, self.flame_timer):
            d.pop(i, None)
        self.lit[idx] = j
        self.flame_state[j] = "rest"
        self.flame_at[j] = self.stick_top(j)
        self.flame_timer[j] = FLAME_JUMP
        self.particles.emit(self.flame_at[j], 25, (0.1, 0.2, 0.1), (0, 0.8, 0), (0.6, 0.6, 0.6),
                            (0.55, 0.8, 1.0, 0.9), 0.9, 0.06)

    def jump_timer(self, i, dt, fp):
        """While resting: every FLAME_JUMP s the flame jumps to another stand."""
        self.flame_timer[i] = self.flame_timer.get(i, FLAME_JUMP) - dt
        if self.flame_timer[i] > 0:
            return
        if glm.length(fp - self.player.pos) < FLAME_WAIT:            # you're close: it waits a moment
            self.flame_timer[i] = 1.5
            return
        free = self.free_sticks(self.world.sticks[i])
        if not free:
            self.flame_timer[i] = FLAME_JUMP
            return
        self.particles.emit(fp, 25, (0.1, 0.2, 0.1), (0, 1.5, 0), (0.6, 0.6, 0.6), (0.55, 0.8, 1.0, 0.9), 0.9, 0.06)
        self.sound("jump", 0.6, fp)
        self.land_flame(i, int(self.rng.choice(free)))

    def flee_step(self, i, dt, fp, dist):
        w, p = self.world, self.player
        t = self.flame_flee_time[i] = self.flame_flee_time[i] + dt
        if dist > 24.0:                                               # it got away: back to a stand
            free = self.free_sticks(fp, 0.0) + [i]
            near = min(free, key=lambda k: glm.length(w.sticks[k] - fp))
            self.flame_state[i] = "return"
            self.flame_target[i] = near
            return
        away = glm.vec3(fp.x - p.pos.x, 0, fp.z - p.pos.z)
        away = away / max(glm.length(away), 1e-3)
        side = glm.vec3(-away.z, 0, away.x)
        weave = math.sin(t * 2.4 + i) * 0.35                         # it zig-zags a little
        d = away + side * weave
        # near the edge of the map it must not run into a corner: turn and run ALONG the
        # edge instead (remove the outward part of the direction, keep the sideways part)
        lo_x, hi_x, lo_z, hi_z = -w.L + 3, w.L - 3, -w.L + 3, w.gate.z - 5
        for dist_to_edge, axis, sign in ((fp.x - lo_x, "x", -1), (hi_x - fp.x, "x", 1),
                                         (fp.z - lo_z, "z", -1), (hi_z - fp.z, "z", 1)):
            if dist_to_edge < 14.0:
                k = 1.0 - dist_to_edge / 14.0                       # 0 far from the edge .. 1 at it
                comp = getattr(d, axis) * sign
                if comp > 0:                                         # heading out: take that part away
                    setattr(d, axis, getattr(d, axis) - sign * comp * min(1.0, 0.4 + k))
                other = "z" if axis == "x" else "x"                  # ...and run along the edge,
                push = 1.0 if getattr(fp, other) >= getattr(p.pos, other) else -1.0   # away from the player
                setattr(d, other, getattr(d, other) + push * k * 1.8)
        if glm.length(d) < 0.5:                                      # cornered: slip past towards the middle
            inward = glm.normalize(glm.vec3(-fp.x, 0, -fp.z))
            d = inward + side * (1.0 if glm.dot(side, inward) >= 0 else -1.0) * 1.5
        d = d / max(glm.length(d), 1e-3)
        speed = FLEE_SPEED if t < FLEE_TIRES else max(3.0, FLEE_SPEED - (t - FLEE_TIRES) * 1.2)
        q = fp + d * speed * dt                                       # a spirit: it flies through the trees
        q.x = max(-w.L + 3, min(w.L - 3, q.x))
        q.z = max(-w.L + 3, min(w.gate.z - 5, q.z))
        h = w.ground(q.x, q.z) + 1.4 + 0.35 * math.sin(t * 3.1)
        self.flame_at[i] = glm.vec3(q.x, h, q.z)

    def update_fires(self, dt):
        """Campfires are made of particles: flames (additive), embers, smoke."""
        ps, rng = self.particles, self.rng
        blue = self.world.gate_unlocked
        for f in getattr(self.world, "gate_torches", []):
            if glm.length(f - self.player.pos) > 60 or not (rng.random() < dt * 45):
                continue
            col = (0.45, 0.7, 1.0, 0.9) if blue else (1.0, 0.45 + 0.2 * rng.random(), 0.12, 0.9)
            ps.emit(f, 1, (0.08, 0.02, 0.08), (0, 1.2, 0), (0.15, 0.3, 0.15), col, 0.5, 0.16)
        for f in self.world.fires:
            if glm.length(f - self.player.pos) > 45:
                continue
            n = int(dt * 80 + rng.random())
            if n:
                ps.emit(f, n, (0.3, 0.05, 0.3), (0, 1.6, 0), (0.3, 0.5, 0.3),
                        (1.0, 0.5 + 0.2 * rng.random(), 0.15, 0.9), 0.65, 0.34)
            if rng.random() < dt * 7:
                ps.emit(f + glm.vec3(0, 0.3, 0), 1, (0.2, 0.1, 0.2), (0, 2.2, 0), (0.6, 0.8, 0.6),
                        (1.0, 0.6, 0.2, 1.0), 2.2, 0.03)
            if rng.random() < dt * 5:
                ps.emit(f + glm.vec3(0, 0.9, 0), 1, (0.2, 0.1, 0.2), (0.15, 0.9, 0.05), (0.2, 0.2, 0.2),
                        (0.12, 0.12, 0.12, 0.35), 4.5, 0.6, additive=False)

    def has(self, reward):
        return reward in self.rewards

    # ==================================================================
    # input
    # ==================================================================
    def on_cursor(self, win, x, y):
        if self.last_cursor is not None:
            self.mouse_dx += x - self.last_cursor[0]
            self.mouse_dy += y - self.last_cursor[1]
        self.last_cursor = (x, y)

    def on_scroll(self, win, dx, dy):
        self.camera.zoom(dy)

    def on_mouse_button(self, win, button, action, mods):
        if action == glfw.PRESS and self.state in ("title", "intro", "chapter", "level_done", "ending"):
            self.advance()

    def capture_mouse(self, on):
        mode = glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL
        if glfw.get_input_mode(self.window, glfw.CURSOR) != mode:
            glfw.set_input_mode(self.window, glfw.CURSOR, mode)
            self.last_cursor = None

    def on_focus(self, win, focused):
        """The window lost the keyboard (another app was clicked): PAUSE, so the game never
        runs on while your keys go somewhere else."""
        self.held.clear()
        if not focused and self.state == "play":
            self.state = "paused"

    def key_down(self, k):
        """Is key k held?  Asked TWO ways: the key events we received (self.held) and
        glfw's own key state - so one missed reading can never drop a key."""
        return k in self.held or glfw.get_key(self.window, k) == glfw.PRESS

    # ---- talking to the spirit -------------------------------------------------
    def can_talk(self):
        return self.spirit is not None and self.state == "play" and self.ride is None

    def on_char(self, win, cp):
        if self.state == "talk" and len(self.typing) < 200 and cp >= 32:
            self.typing += chr(cp)

    def spirit_state(self):
        """What the game knows, told to the spirit each time you speak (so its riddles are TRUE)."""
        cfg, p = self.cfg, self.player
        out = ["Chapter: %s - %s." % (cfg["name"], cfg.get("subtitle", "")),
               "The wraith's task here: %s" % cfg["objective"],
               "Lantern oil: %d%%." % int(p.battery)]
        mere_, keep_ = getattr(self, "mere", None), getattr(self, "keep", None)
        if mere_ is not None:
            import mere as MR
            out.append("Soul flames found here: %d of 3." % len(mere_.broken))
            n = mere_.target()
            if n:
                d = glm.length(glm.vec3(mere_.pos[n].x - p.pos.x, 0, mere_.pos[n].z - p.pos.z))
                out.append("The next soul is hidden at: %s. Your current riddle for it: \"%s\"" % (n, MR.SITES[n][3]))
                out.append("Distance from the wraith to it: %d metres (%s)." % (d, "very near" if d < 12 else
                           "near" if d < 35 else "far" if d < 90 else "very far"))
            hs = self.cfg["half_size"]
            near = min(MR.SITES, key=lambda k: (MR.SITES[k][0][0] * hs - p.pos.x) ** 2 + (MR.SITES[k][0][1] * hs - p.pos.z) ** 2)
            out.append("The landmark nearest the wraith: %s." % near)
        elif keep_ is not None:
            out.append("Souls found in the keep: %d of 2 (%s)." % (len(keep_.taken), ", ".join(sorted(keep_.taken)) or "none"))
            out.append("Your current riddle: \"%s\"" % keep_.riddle_text())
            if keep_.finale is not None:
                out.append("THE WRAITH HAS REACHED THE HEART (the finale). Thou hast told it the truth: it is Edric Vane.")
        else:
            out.append("Soul flames taken here: %d of %d. The flames flee from the wraith and move between "
                       "the ruins; the map shows them." % (self.flames_taken, self.flames_needed))
            if self.lit:
                d = min(glm.length(self.flame_pos(i) - p.pos) for i in self.lit)
                out.append("Nearest free flame: %d metres away." % d)
            out.append("Thy voice has only just woken; it is faint here.")
        if self.danger > 0.4:
            out.append("A Harvester is close to the wraith right now.")
        return "\n".join(out)

    def on_key(self, win, key, scancode, action, mods):
        if action == glfw.RELEASE:
            self.held.discard(key)
            if key == glfw.KEY_T and self.t_down is not None:        # T let go: a tap, or the end of speech
                held_for, self.t_down = self.time - self.t_down, None
                if self.spirit is not None and self.spirit.listening:
                    self.spirit.stop_listening(self.spirit_state())
                elif held_for < 0.35 and self.state == "play":
                    if getattr(self, "mere", None) is not None:
                        self.mere.repeat_riddle()
                    elif getattr(self, "keep", None) is not None:
                        self.keep.repeat_riddle()
            return
        if self.state == "talk":                                      # writing to the spirit
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER) and action == glfw.PRESS:
                if self.typing.strip():
                    self.spirit.ask(self.typing, self.spirit_state())
                self.typing, self.state = "", "play"
            elif key == glfw.KEY_ESCAPE and action == glfw.PRESS:
                self.typing, self.state = "", "play"
            elif key == glfw.KEY_BACKSPACE:
                self.typing = self.typing[:-1]
            return
        self.held.add(key)
        if action != glfw.PRESS:
            return
        s = self.state
        if s == "play" and key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER) and self.can_talk() and not self.spirit.busy:
            self.state, self.typing = "talk", ""
            self.held.clear()
            return
        if s == "play" and key == glfw.KEY_T:
            self.t_down = self.time
        if key in (glfw.KEY_ENTER, glfw.KEY_SPACE, glfw.KEY_KP_ENTER):
            if s in ("title", "intro", "chapter", "level_done", "ending"):
                self.advance()
            elif s == "note":
                self.state = "play"
            elif s == "caught":
                self.retry()
        elif key in (glfw.KEY_ESCAPE, glfw.KEY_P):
            if s == "play":
                self.state = "paused"
            elif s == "paused":
                self.state = "play"
            elif s == "note":
                self.state = "play"
            elif key == glfw.KEY_ESCAPE and s in ("title", "ending"):
                glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_I:
            self.show_info = not self.show_info
        elif key == glfw.KEY_LEFT_BRACKET:
            self.render_scale = max(0.3, round(self.render_scale - 0.05, 2))
            self.say(f"Render scale {self.render_scale:.2f}")
        elif key == glfw.KEY_RIGHT_BRACKET:
            self.render_scale = min(1.0, round(self.render_scale + 0.05, 2))
            self.say(f"Render scale {self.render_scale:.2f}")
        elif key == glfw.KEY_Q and s == "paused":
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R and s in ("caught", "paused"):
            self.retry()
        elif s == "play":
            if key == glfw.KEY_F:
                if self.player.battery > 0:
                    self.player.light_on = not self.player.light_on
            elif key == glfw.KEY_V:
                self.camera.first_person = not self.camera.first_person
            elif key == glfw.KEY_B:
                self.beam_enabled = not self.beam_enabled
                self.say("Volumetric beam " + ("ON" if self.beam_enabled else "OFF"))
            elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_KP_1, glfw.KEY_KP_2) and getattr(self, "keep", None) is not None:
                self.keep.choose(1 if key in (glfw.KEY_1, glfw.KEY_KP_1) else 2)           # "say it again" (later: hold T to TALK to the spirit)
            elif key == glfw.KEY_E:
                note = self.nearby_note()
                if note is not None:
                    if not note.taken:
                        note.taken = True
                        self.notes_read_total += 1
                    self.note_text = note.text
                    self.state = "note"

    def advance(self):
        """ENTER on a menu / story screen."""
        s = self.state
        if s == "title":
            self.state = "intro"
            self.run_start = self.time
            self.rewards.clear()
            self.notes_read_total = 0
            self.keys_total = 0
        elif s == "intro":
            self.state = "chapter"
        elif s == "chapter":
            self.state = "play"
            self.fade = 0.6
            self.camera.distance = self.camera.current = 4.2
            self.camera.pitch = -0.12
        elif s == "level_done":
            if self.level_index + 1 < len(LEVELS):
                self.load_level(self.level_index + 1)
                self.state = "chapter"
                self.fade = 1.0
        elif s == "ending":
            self.load_level(0)
            self.state = "title"
            self.fade = 1.0

    def retry(self):
        self.load_level(self.level_index)
        self.state = "chapter"
        self.fade = 1.0

    def say(self, text, seconds=3.5):
        self.messages.append([text, seconds])
        self.messages = self.messages[-3:]

    def nearby_note(self):
        p = self.player.pos
        best, best_d = None, 2.4
        for it in self.world.items:
            if it.kind == "note":
                d = math.hypot(it.pos.x - p.x, it.pos.z - p.z)
                if d < best_d:
                    best, best_d = it, d
        return best

    # ==================================================================
    # flashlight
    # ==================================================================
    def flashlight(self):
        """Returns (on, position, direction, inner_deg, outer_deg, range, intensity)."""
        p = self.player
        if self.has("lens"):
            inner, outer, rng = 17.0, 27.0, 32.0
        else:
            inner, outer, rng = 12.0, 19.0, 24.0
        intensity = 1.0
        if p.battery < 20:                               # dying battery flickers
            flick = math.sin(self.time * 31) * math.sin(self.time * 7.3) + math.sin(self.time * 2.1)
            if flick > 1.1 - p.battery / 25:
                intensity = 0.15
            intensity *= 0.55 + p.battery / 45
        on = False                       # the wraith carries a LANTERN (point light), no spotlight
        if self.camera.first_person:
            pos = self.camera.position + glm.vec3(0, -0.25, 0) - \
                glm.vec3(-math.cos(self.camera.yaw), 0, math.sin(self.camera.yaw)) * 0.2
        else:
            pos = p.torch_tip
        direction = glm.normalize(self.camera.aim_point(28.0) - pos)
        return on, pos, direction, inner, outer, rng, intensity

    def lantern_on(self):
        return self.player.light_on and self.player.battery > 0

    def creature_lit(self, c, light):
        # the lantern's light holds the creature still when it comes close
        if not self.lantern_on() or c.fade < 0.3:
            return False
        return c.distance_to(self.player.lantern_pos) < 8.0

    def creature_in_beam(self, c, light):
        """(old flashlight version, kept for reference: is c inside the spotlight cone?)"""
        on, pos, d, inner, outer, rng, intensity = light
        if not on or intensity < 0.3 or c.fade < 0.3:
            return False
        cos_outer = math.cos(math.radians(outer + 3))
        for point in (c.chest(), c.pos + glm.vec3(0, 2.7, 0), c.pos + glm.vec3(0, 1.0, 0)):
            v = point - pos
            dist = glm.length(v)
            if dist < rng * 0.9 and glm.dot(v / dist, d) > cos_outer:
                return True
        return False

    # ==================================================================
    # weather: the fog surge
    # ==================================================================
    def start_fog_surge(self, duration=None):
        self.surge_target = 1.0
        self.surge_end = self.surge_clock + (duration or float(self.rng.uniform(30, 50)))
        self.surge_next = None
        self.say("A cold fog rolls in... keep your lantern burning.", 4.5)
        self.sound("surge", 1.0)
        # something comes with the fog: a ghost rises somewhere out there and hunts you
        if self.state == "play" and not any(getattr(c, "from_fog", False) for c in self.creatures):
            g = Creature(self.player.pos, 4.6)
            g.from_fog = True
            g.teleport_far(self.player, self.world, self.rng, (22, 30))
            g.delay = 2.5                                   # a moment of dread before it moves
            self.creatures.append(g)
            self.whisper_timer = 2.0

    def update_fog_surge(self, dt):
        self.surge_clock += dt
        if self.surge_next is not None and self.surge_clock >= self.surge_next:
            self.start_fog_surge()
        if self.surge_end is not None and self.surge_clock >= self.surge_end:
            self.surge_target, self.surge_end = 0.0, None
            self.say("The fog thins again.", 3.0)
            for c in self.creatures:
                if getattr(c, "from_fog", False):
                    c.leaving = True                            # it melts back into the fog
            if self.rng.random() < 0.55:                      # maybe it comes back later
                self.surge_next = self.surge_clock + float(self.rng.uniform(80, 160))
        # ease in and out over a few seconds (exponential smoothing)
        self.surge += (self.surge_target - self.surge) * min(1.0, dt * 0.35)

    def compute_env(self):
        """The light and fog for this frame: the chapter's own values, blended
        towards a thick, dark fog by the surge amount s."""
        cfg, s = self.cfg, self.surge
        k = getattr(self, "surge_dark", 1.0)          # how dark a surge gets (the ride's is darker)
        fm = getattr(self, "fog_mult", 1.0)          # the ride thins the fog for a while (the castle appears)
        look = dict(cfg["look"])
        look["exposure"] = look["exposure"] * (1.0 - min(0.4, 0.12 * k) * s)
        look["vignette"] = look["vignette"] + 0.18 * k * s
        look["saturation"] = look["saturation"] * (1.0 - 0.35 * s)
        self.env = dict(
            fog_color=tuple(c * (1.0 - min(0.85, 0.5 * k) * s) for c in cfg["fog_color"]),
            fog_density=cfg["fog_density"] * (1.0 + 1.4 * s) * fm,
            ambient=tuple(c * (1.0 - min(0.85, 0.55 * k) * s) for c in cfg["ambient"]),
            ambient_ground=tuple(c * (1.0 - min(0.85, 0.5 * k) * s) for c in cfg.get("ambient_ground", (0.1, 0.1, 0.1))),
            moon_color=tuple(c * (1.0 - min(0.9, 0.65 * k) * s) for c in cfg["moon_color"]),
            sky_visibility=min(1.0, cfg["sky_visibility"] * (1.0 - 0.85 * s) * (2.0 - fm)),
            look=look,
        )

    def warm_up(self):
        """Draw a few hidden frames with EVERYTHING on screen once (a ghost right in
        front of the camera, the fog surge, particles, the lantern shadow).  The graphics
        driver prepares shaders and states the first time they are used; doing that now,
        behind the loading screen, means no hitch the first time a ghost appears."""
        if self.ride is not None or self.window is None:
            return
        saved = (self.state, self.surge, self.camera.yaw, self.camera.pitch)
        p = self.player
        ghost = Creature(p.pos, 4.0)
        f = glm.vec3(math.sin(self.camera.yaw), 0, math.cos(self.camera.yaw))
        ghost.pos = p.pos + f * 4.0
        ghost.active, ghost.fade, ghost.lit = True, 1.0, 1.0
        self.creatures.append(ghost)
        self.state, self.surge = "play", 1.0
        self.particles.emit(p.pos + f * 3 + glm.vec3(0, 1, 0), 40, (0.5, 0.5, 0.5), (0, 0.5, 0),
                            (0.5, 0.5, 0.5), (1.0, 0.6, 0.2, 1.0), 0.3, 0.05)
        self.particles.emit(p.pos + f * 3 + glm.vec3(0, 1, 0), 40, (0.5, 0.5, 0.5), (0, 0.5, 0),
                            (0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.4), 0.3, 0.1, additive=False)
        for _ in range(3):
            self.camera.update(1 / 60, p, self.world)
            ghost.parts()
            self.render()
        GL.glFinish()                                   # wait until the GPU really did it all
        self.creatures.remove(ghost)
        self.state, self.surge, self.camera.yaw, self.camera.pitch = saved
        self.particles.update(10.0, 0.0, p.pos, self.world)      # the test sparks die at once

    # ==================================================================
    # update
    # ==================================================================
    def update_spirit(self, dt):
        """Hold T to speak; the spirit's answers come back sentence by sentence (spirit.py)."""
        sp = self.spirit
        if sp is None:
            return
        if (self.t_down is not None and not sp.listening and self.time - self.t_down > 0.35
                and self.can_talk() and sp.can_listen and not sp.busy):
            sp.start_listening()
        if sp.listening and not self.can_talk():                    # (paused, chapter over...)
            sp.stop_listening(self.spirit_state())
        while not sp.lines.empty():
            self.spirit_said.append(sp.lines.get())
        if self.spirit_said and self.caption is None:
            line = self.spirit_said.pop(0)
            secs = max(3.0, 1.2 + 0.42 * len(line.split()))
            self.caption, self.caption_total = [line, secs], secs
        # EVERY line the spirit says is spoken aloud - its answers, the riddles, the ride, the
        # finale - and its subtitle stays up until the voice has finished (Miro, 10 Dec)
        c = self.caption
        if c is not None and c is not getattr(self, "_voiced_caption", None):
            self._voiced_caption, self._stretched = c, False
            sp.speak(c[0])
        if c is not None and not getattr(self, "_stretched", True) and c[0] in sp.voiced:
            self._stretched = True
            shown = getattr(self, "caption_total", c[1]) - c[1]
            if sp.voiced[c[0]] + 0.6 - shown > c[1]:
                c[1] = sp.voiced[c[0]] + 0.6 - shown
                self.caption_total = shown + c[1]
        self.heard_timer = max(0.0, getattr(self, "heard_timer", 0.0) - dt)
        if sp.heard is not None:
            self.heard_line, self.heard_timer, sp.heard = sp.heard, 6.0, None

    def update(self, dt):
        self.time += dt
        self.fade += (self.fade_target - self.fade) * min(1.0, dt * 1.5)
        self.caught_flash = max(0.0, self.caught_flash - dt)
        self.hit_flash = max(0.0, getattr(self, "hit_flash", 0.0) - dt * 1.2)
        for m in self.messages:
            m[1] -= dt
        self.messages = [m for m in self.messages if m[1] > 0]
        if self.caption is not None:
            self.caption[1] -= dt
            if self.caption[1] <= 0:
                self.caption = None
        self.update_spirit(dt)

        for d in self.dragons:
            d.update(dt)
        if self.state in ("title", "play"):
            self.update_fires(dt)
        s = self.state
        if s == "title":
            # behind the character, looking down the path towards the castle
            p = self.player
            self.camera.yaw = math.sin(self.time * 0.08) * 0.12
            self.camera.pitch = 0.16
            self.camera.distance = 5.5
            self.camera.update(dt, p, self.world)
            p.time += dt
            p.parts()
            self.particles.update(dt, self.time, p.pos, self.world)
            return
        if s != "play":
            self.player.parts()
            return
        if self.ride is not None:                       # the trailer ride runs its own script (ride.py)
            self.level_time += dt
            self.ride.update(dt)
            return
        if self.level_time == 0.0:                      # safety: every chapter starts at its own spawn point
            w0 = self.world
            if glm.length(glm.vec3(self.player.pos.x - w0.spawn.x, 0, self.player.pos.z - w0.spawn.z)) > 5.0:
                self.player.pos = glm.vec3(w0.spawn.x, w0.walk_height(w0.spawn.x, w0.spawn.z), w0.spawn.z)
        self.update_fog_surge(dt)
        if self.keep is None:                           # (the scripted scares are for the woods)
            self.scares.update(dt)

        self.level_time += dt
        win, p, w, cam = self.window, self.player, self.world, self.camera

        # ---- input ------------------------------------------------------
        if not self.selftest:
            cam.mouse(self.mouse_dx, self.mouse_dy)
        self.mouse_dx = self.mouse_dy = 0.0
        fwd = right = 0.0
        run = False
        if not self.selftest:
            key = self.key_down
            fwd = (1 if key(glfw.KEY_W) or key(glfw.KEY_UP) else 0) - (1 if key(glfw.KEY_S) or key(glfw.KEY_DOWN) else 0)
            right = (1 if key(glfw.KEY_D) or key(glfw.KEY_RIGHT) else 0) - (1 if key(glfw.KEY_A) or key(glfw.KEY_LEFT) else 0)
            run = key(glfw.KEY_LEFT_SHIFT) or key(glfw.KEY_RIGHT_SHIFT)
        else:
            fwd, right, run = getattr(self, "test_input", (0, 0, False))

        before = glm.vec3(p.pos)
        p.update(dt, fwd, right, run, cam.yaw, cam.pitch, w)
        cam.fov += ((60.0 + 9.0 * p.running) - cam.fov) * min(1.0, dt * 3.0)    # SPEED: the view widens
        self.check_stuck(dt, fwd, right, before)
        cam.update(dt, p, w)
        p.parts()                                       # also updates p.torch_tip

        # ---- battery ------------------------------------------------------
        if p.light_on and p.battery > 0:
            drain = self.cfg["battery_drain"] * (0.6 if self.has("wick") else 1.0)
            if any(c.active and c.fade > 0.5 and c.lit > 0.5 for c in self.creatures):
                drain *= 3.0                    # holding a ghost back with the light burns the oil fast
            p.battery = max(0.0, p.battery - drain * dt)
            if p.battery == 0:
                p.light_on = False
                self.say("Your lantern went out.")

        # ---- items ----------------------------------------------------------
        for it in w.items:
            if it.taken or it.kind != "battery":
                continue
            d = math.hypot(it.pos.x - p.pos.x, it.pos.z - p.pos.z)
            if d < 1.6:
                it.taken = True
                p.battery = min(100.0, p.battery + 40)
                if not p.light_on:
                    p.light_on = True
                self.say("Lantern oil  +40%")
                self.sound("chime", 0.4)
                self.particles.emit(it.pos + glm.vec3(0, 0.3, 0), 30, (0.1, 0.1, 0.1), (0, 0.8, 0),
                                    (0.8, 0.8, 0.8), (1.0, 0.65, 0.2, 1.0), 1.0, 0.05)
        self.update_flames(dt)
        if self.mere is not None:
            holding = (not self.selftest) and self.key_down(glfw.KEY_E)
            self.mere.update(dt, holding)
        if self.keep is not None:
            self.keep.update(dt)
            if self.state != "play":
                return
        if w.gate_unlocked:
            w.gate_open = min(1.0, w.gate_open + dt * 0.35)
            g = w.gate
            if self.rng.random() < dt * 25:                 # pale motes rising from the open gate
                self.particles.emit(g + glm.vec3(0, 1.5, 0.5), 1, (2, 1.5, 0.3), (0, 0.6, 0),
                                    (0.2, 0.3, 0.2), (0.6, 0.8, 1.0, 0.8), 3.0, 0.06)

        # splashes in water
        if p.splash and self.rng.random() < dt * 20:
            self.particles.emit(p.pos + glm.vec3(0, 0.1, 0), 3, (0.3, 0.05, 0.3), (0, 1.2, 0),
                                (0.8, 0.5, 0.8), (0.5, 0.6, 0.6, 0.35), 0.5, 0.05, additive=False)

        # ---- creatures -------------------------------------------------------
        light = self.flashlight()
        nearest = 99.0
        for c in self.creatures:
            lit = self.creature_lit(c, light)
            c.update(dt, p, lit, w, self.rng)
            if getattr(c, "leaving", False):
                c.fade = max(0.0, c.fade - dt * 0.6)
                c.respawning = 99.0
                continue
            if getattr(c, "just_appeared", False):          # it is suddenly THERE
                self.sound("whisper", 1.0, c.chest())
                self.sound("hit", 0.25, c.chest())
            if c.active and c.fade > 0.2:
                d = c.distance_to(p.pos)
                nearest = min(nearest, d)
                if self.rng.random() < dt * 10:              # grey mist dragging behind its hem
                    self.particles.emit(c.pos + glm.vec3(0, 0.25, 0), 1, (0.6, 0.15, 0.6), (0, 0.25, 0),
                                        (0.25, 0.1, 0.25), (0.25, 0.28, 0.32, 0.35 * c.fade), 2.2, 0.55,
                                        additive=False)
                if lit and self.rng.random() < dt * 30:      # it "burns" in the light
                    self.particles.emit(c.chest(), 1, (0.3, 0.8, 0.3), (0, 1.0, 0), (0.6, 0.6, 0.6),
                                        (1.0, 0.35, 0.15, 0.8), 0.8, 0.05)
                if getattr(c, "swing_started", False):          # it raises the scythe: a whoosh
                    c.swing_started = False
                    self.sound("swoosh", 0.8, c.chest())
                struck = getattr(c, "hit_now", False)
                if struck and getattr(c, "from_fog", False) and c.respawning <= 0:
                    # the fog ghost does not kill you: it tears away your lantern oil and vanishes
                    p.battery = max(0.0, p.battery - 35.0)
                    self.hit_flash = 1.0
                    cam.shake = 1.5
                    self.particles.emit(c.chest(), 80, (0.4, 0.8, 0.4), (0, 0.5, 0), (2.0, 1.5, 2.0),
                                        (0.5, 0.75, 1.0, 0.8), 1.2, 0.09)
                    c.respawning = 9.0                       # gone for a while, then it hunts again
                    self.say("It tore at your lantern! Your oil spills into the dark...", 3.5)
                    self.sound("hit", 1.0)
                    self.sound("scream", 0.6, c.chest())
                elif struck and not getattr(c, "from_fog", False) and c.respawning <= 0:
                    if p.battery <= 0.0:                     # no light left to tear: it takes YOU
                        self.state = "caught"
                        self.sound("scream", 1.0)
                        self.sound("hit", 1.0)
                        self.caught_flash = 1.0
                        self.capture_mouse(False)
                    else:                                    # its claws tear at you: oil spills, you reel back
                        p.battery = max(0.0, p.battery - 30.0)
                        self.hit_flash = 1.0
                        cam.shake = 1.6
                        away = glm.vec3(p.pos.x - c.pos.x, 0, p.pos.z - c.pos.z)
                        if glm.length(away) > 1e-3:
                            q = w.collide(p.pos + glm.normalize(away) * 1.8, 0.3)
                            p.pos = glm.vec3(q.x, w.walk_height(q.x, q.z), q.z)
                        c.respawning = float(self.rng.uniform(6, 10))
                        self.say("Its scythe tore through you! Your oil spills into the dark..." if p.battery > 0
                                 else "Your lantern is empty. The next one will take you.", 3.5)
                        self.sound("hit", 1.0)
                        self.sound("scream", 0.7, c.chest())
        self.creatures = [c for c in self.creatures if not (getattr(c, "leaving", False) and c.fade <= 0.0)]
        self.danger = max(0.0, 1.0 - nearest / 16.0)
        chasing = any(getattr(c, "mode", "") == "chase" and c.fade > 0.3 for c in self.creatures)
        want = min(1.0, self.danger * (1.4 if chasing else 1.0))
        self.fear = getattr(self, "fear", 0.0)
        self.fear += (want - self.fear) * min(1.0, dt * (4.0 if want > self.fear else 1.2))
        # LIGHTS FLICKER when a ghost is near: the lantern and lamps sputter and dim, abruptly
        k = max(0.0, 1.0 - nearest / 15.0)
        if self.rng.random() < dt * 14:
            self.flicker = 1.0 if self.rng.random() > k * 0.8 else float(self.rng.uniform(0.08, 0.55))
        cam.shake = max(0.0, (self.danger - 0.55) * 2.0)

        # ---- Adam waves when he sees your light ------------------------------
        if self.adam is not None:
            a = self.adam
            a.time += dt
            d = math.hypot(a.pos.x - p.pos.x, a.pos.z - p.pos.z)
            a.wave += ((1.0 if d < 18 else 0.0) - a.wave) * min(1.0, dt * 3)

        self.particles.update(dt, self.time, p.pos, w)

        # ---- end of the chapter ---------------------------------------------
        if w.passed_gate(p.pos):
            if self.cfg["reward"]:
                self.rewards.add(self.cfg["reward"]["id"])
                self.state = "level_done"
            else:
                self.state = "ending"
                self.end_time = self.time - self.run_start
            self.fade = 1.0
            self.capture_mouse(False)

    # ==================================================================
    # rendering
    # ==================================================================
    def set_scene_uniforms(self, sh, view, proj, cam_pos, light):
        cfg, w, env = self.cfg, self.world, self.env
        sh.use()
        sh.set_mat4("view", view)
        sh.set_mat4("projection", proj)
        sh.set_vec3("viewPos", cam_pos)
        sh.set_float("time", self.time)
        sh.set_vec3("ambient", env["ambient"])
        sh.set_vec3("ambientGround", env["ambient_ground"])
        sh.set_float("fogScale", 1.0)
        sh.set_vec3("moon.direction", -MOON_DIR)
        sh.set_vec3("moon.color", env["moon_color"])
        sh.set_vec3("fogColor", env["fog_color"])
        sh.set_float("fogDensity", env["fog_density"])
        sh.set_float("beamStrength", 0.12 if self.beam_enabled else 0.0)

        on, pos, d, inner, outer, rng, intensity = light
        sh.set_int("flashlight.on", 1 if on else 0)
        sh.set_vec3("flashlight.position", pos)
        sh.set_vec3("flashlight.direction", d)
        sh.set_float("flashlight.cutOff", math.cos(math.radians(inner)))
        sh.set_float("flashlight.outerCutOff", math.cos(math.radians(outer)))
        sh.set_vec3("flashlight.color", glm.vec3(1.0, 0.92, 0.75) * 1.6 * intensity)
        sh.set_float("flashlight.range", rng)

        # pick the 8 point lights closest to the player
        lights = []
        t = self.time
        fill = 1 if self.lantern_on() else 0
        if fill:
            # the wraith's lantern: a warm POINT light that moves with the swinging lantern
            f = (1.0 + 0.08 * math.sin(t * 11) * math.sin(t * 4.3)) * getattr(self, "flicker", 1.0)
            lights.append((self.player.lantern_pos, (1.5 * f, 1.0 * f, 0.5 * f), 8.5))
        for i in self.lit:
            f = 1.0 + 0.15 * math.sin(t * 13 + i)
            lights.append((self.flame_pos(i), (0.5 * f, 0.85 * f, 1.6 * f), 8.0))
        for it in w.items:
            if it.kind == "battery" and not it.taken:                    # the oil flask's warm glow
                f = 1.0 + 0.15 * math.sin(t * 3.1 + it.phase)
                lights.append((it.pos + glm.vec3(0, 0.35, 0), (1.3 * f, 0.62 * f, 0.16 * f), 3.8))
        for name, p in w.point_lights:
            if name == "gate_orb":
                f = 1.0 + 0.2 * math.sin(t * 11 + p.x) * math.sin(t * 4.1)
                if w.gate_unlocked:
                    lights.append((p, (0.6 * f, 0.9 * f, 1.8 * f), 13.0))
                else:
                    lights.append((p, (1.8 * f, 0.8 * f, 0.3 * f), 11.0))
            elif name == "cabin":
                f = 1.0 + 0.15 * math.sin(t * 9) * math.sin(t * 3.7)            # candle flicker
                lights.append((p, (1.4 * f, 0.7 * f, 0.25 * f), 10.0))
            elif name == "lamp":
                b = self.scares.lamp_brightness(p) * getattr(self, "flicker", 1.0)
                if b > 0.02:
                    lights.append((p, (1.5 * b, 0.95 * b, 0.45 * b), 11.0))
            elif name == "candle":
                f = 1.0 + 0.25 * math.sin(t * 13 + p.x) * math.sin(t * 5.3)
                lights.append((p, (1.6 * f, 0.9 * f, 0.35 * f), 5.0))
            elif name == "spirit":                       # Chapter III: the greater spirit's pale light
                f = 0.8 + 0.25 * math.sin(t * 1.1)
                lights.append((p, (0.75 * f, 1.0 * f, 0.8 * f), 16.0))
            elif name == "chandelier":                   # Chapter III: the throne hall's candles
                f = 1.0 + 0.12 * math.sin(t * 9 + p.x) * math.sin(t * 3.1)
                lights.append((p, (1.9 * f, 1.1 * f, 0.45 * f), 24.0))
            elif name == "throne":                       # Chapter III: a deep red glow on the lord's seat
                f = 1.0 + 0.1 * math.sin(t * 2.3) * math.sin(t * 0.9)
                lights.append((p, (2.6 * f, 0.75 * f, 0.3 * f), 13.0))
            elif name == "walltorch":                    # Chapter III: torches on the keep's walls
                f = 1.0 + 0.2 * math.sin(t * 11.0 + p.x) * math.sin(t * 4.3 + p.z) + 0.07 * math.sin(t * 27 + p.z)
                lights.append((p, (2.1 * f, 1.0 * f, 0.32 * f), 15.0))
            elif name == "fire":
                f = 1.0 + 0.22 * math.sin(t * 9.0) * math.sin(t * 3.3 + 1.0) + 0.1 * math.sin(t * 23)
                lights.append((p, (2.6 * f, 1.25 * f, 0.45 * f), 15.0))
            elif name == "torch":                        # the torch on the trailer
                k = self.ride.torch_power if self.ride else 1.0
                f = (1.0 + 0.2 * math.sin(t * 11.0) * math.sin(t * 4.7) + 0.08 * math.sin(t * 29)) * k
                lights.append((p, (2.2 * f, 1.2 * f, 0.4 * f), 12.0))
        pp = self.player.pos
        lights[fill:] = sorted(lights[fill:], key=lambda l: glm.length(l[0] - pp))
        lights = lights[:8]
        # BLOB SHADOWS (lighting.glsl): the wraith's soft shadow on the ground, the dragon's
        blobs = ([] if self.camera.first_person else self.player.ground_blobs()) + getattr(self, "blobs", [])
        blobs = blobs[:6]
        sh.set_int("numBlobs", len(blobs))
        for i, (c, r) in enumerate(blobs):
            sh.set_vec4(f"blobs[{i}]", (c.x, c.y, c.z, r))
        sh.set_vec3("blobDir", glm.normalize(glm.vec3(-MOON_DIR.x * 0.25, -1.0, -MOON_DIR.z * 0.25)))
        sh.set_int("lanternShadow", 1 if fill and self.shadow.active else 0)
        sh.set_int("shadowMap", SHADOW_UNIT)
        sh.set_float("shadowFar", self.shadow.far)
        self.shadow.bind()
        sh.set_int("numPoints", len(lights))
        for i, (p, c, r) in enumerate(lights):
            sh.set_vec3(f"points[{i}].position", p)
            sh.set_vec3(f"points[{i}].color", c)
            sh.set_float(f"points[{i}].radius", r)
        for unit in (1, 2, 3, 5):                 # never leave a sampler with nothing bound (driver warning)
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex["white"])
        GL.glActiveTexture(GL.GL_TEXTURE0)
        sh.set_int("diffuseTex", 0)
        sh.set_int("mudTex", 1)
        sh.set_int("snowTex", 2)
        sh.set_int("maskTex", 3)
        sh.set_int("unlit", 0)
        sh.set_int("terrain", 0)
        fade = sh is self.scene and self.state != "title" and not self.camera.first_person
        sh.set_int("occluderFade", 1 if fade else 0)
        sh.set_vec3("focusPos", self.player.pos + glm.vec3(0, 1.2, 0))
        sh.set_float("alphaCutoff", 0.0)
        sh.set_float("sway", 0.0)
        sh.set_vec2("uvOffset", 0, 0)
        sh.set_int("useNormalMap", 0)
        sh.set_int("glossInAlpha", 0)
        sh.set_vec3("rimColor", (0, 0, 0))
        self._eye = glm.vec3(cam_pos)

    def draw(self, mesh, model, texture, tint=(1, 1, 1), emission=(0, 0, 0), alpha=1.0,
             uv_scale=(1, 1), spec=0.15, shininess=16.0, alpha_cutoff=0.0, sway=0.0, fog_scale=1.0):
        """Draw one mesh with the scene shader (already in use)."""
        sh = self.scene
        sh.set_float("alphaCutoff", alpha_cutoff)
        sh.set_float("sway", sway)
        sh.set_float("fogScale", fog_scale)
        sh.set_mat4("model", model)
        sh.set_mat3("normalMatrix", glm.transpose(glm.inverse(glm.mat3(model))))
        sh.set_vec3("tint", tint)
        sh.set_vec3("emission", emission)
        sh.set_float("alpha", alpha)
        sh.set_vec2("uvScale", uv_scale)
        sh.set_float("specStrength", spec)
        sh.set_float("shininess", shininess)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, texture if isinstance(texture, (int, np.integer))
                         else self.tex[texture])
        mesh.draw()

    def draw_parts(self, parts):
        old = self.scene._values.get("occluderFade", 0)
        self.scene.set_int("occluderFade", 0)          # characters themselves never fade
        sh = self.scene
        for pt in parts:
            mesh = self.meshes[pt.mesh] if isinstance(pt.mesh, str) else pt.mesh   # a cloth brings its own mesh
            # an imported model's texture keeps GLOSS in its alpha channel (models.py), not see-through
            sh.set_int("glossInAlpha", 1 if isinstance(pt.texture, (int, np.integer)) else 0)
            if pt.flow is not None:                     # cloth waves (scene.vs)
                sh.set_float("flow", pt.flow[0])
                sh.set_float("flowTop", pt.flow[1])
                sh.set_vec3("flowTrail", pt.flow[2])
            self.draw(mesh, pt.matrix, pt.texture, pt.tint, pt.emission, pt.alpha, fog_scale=pt.fog_scale)
            if pt.flow is not None:
                sh.set_float("flow", 0.0)
        sh.set_int("glossInAlpha", 0)
        self.scene.set_int("occluderFade", old)

    def draw_world(self, minimap=False):
        w, t = self.world, self.time
        sh = self.scene
        for b in w.batches:
            if minimap and not b.on_minimap:
                continue
            if b.terrain:                       # the ground blends grass / mud path / snow with a mask
                sh.set_int("terrain", 1)
                sh.set_vec4("maskRect", w.mask_rect)
                for unit, tex in ((1, self.tex["mud"]), (2, self.tex["snow"]), (3, w.mask_tex)):
                    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            self.draw(b.mesh, IDENTITY, b.texture, b.tint, b.emission, uv_scale=b.uv_scale,
                      spec=b.spec, shininess=b.shininess, alpha_cutoff=b.alpha_cutoff,
                      sway=0.0 if minimap else b.sway)
            if b.terrain:
                sh.set_int("terrain", 0)
                if not minimap:
                    self.draw_swoop_shadow()
        # the gate
        for m in w.door_matrices():
            self.draw(w.door_mesh, m, "metal", (0.6, 0.6, 0.65), spec=0.6, shininess=48)
        for i in self.lit:                       # soul flame cores (a glowing teardrop)
            f = 1.0 + 0.12 * math.sin(t * 17 + i * 2)
            m = glm.scale(glm.translate(IDENTITY, self.flame_pos(i) + glm.vec3(0, 0.08, 0)), glm.vec3(0.22, 0.46 * f, 0.22))
            self.draw(self.meshes["sphere"], m, "white", (0, 0, 0), (1.1, 1.6, 2.4))
        if self.mere is not None and not minimap:
            self.mere.draw()
        if self.keep is not None and not minimap:
            self.keep.draw()
        if not minimap:                          # far too small to see on the map
            self.draw_props(w.props)
        if not minimap:
            # far scenery: castle, cliff, mountains - with much less fog
            for b in w.backdrop:
                self.draw(b.mesh, IDENTITY, b.texture, b.tint, b.emission, spec=b.spec,
                          shininess=b.shininess, fog_scale=b.fog_scale)
            for d in self.dragons:
                if self.in_view(d.pos, 20.0):            # skip dragons behind the camera
                    self.draw_parts(d.parts(0.14))
            self.draw_parts(self.scares.swoop_parts())
            # dead lamps: a dark pane over the glowing glass
            for name, p in w.point_lights:
                if name == "lamp":
                    b = self.scares.lamp_brightness(p)
                    if b < 0.98:
                        m = glm.scale(glm.translate(IDENTITY, p), glm.vec3(0.27, 0.43, 0.27))
                        self.draw(self.meshes["box"], m, "white", (0.03, 0.03, 0.03),
                                  emission=(1.7 * b, 0.6 * b, 0.1 * b))
        # items
        for it in w.items:
            if it.kind == "note":
                m = glm.translate(IDENTITY, it.pos + glm.vec3(0, 0.51, 0))
                m = glm.rotate(m, it.phase, glm.vec3(0, 1, 0))
                glow = 0.02 if it.taken else 0.09
                self.draw(self.meshes["paper"], m, "paper", emission=(glow, glow * 0.9, glow * 0.7))
            elif it.taken:
                continue
            elif it.kind == "battery":
                # LANTERN OIL: a round glass flask in a leather harness with a cork (Sketchfab
                # "Basic Bottle"), full of glowing amber oil.  It turns slowly, leaning a little.
                m = glm.translate(IDENTITY, it.pos + glm.vec3(0, 0.02, 0))
                m = glm.rotate(m, it.phase + t * 0.4, glm.vec3(0, 1, 0))
                m = glm.rotate(m, 0.12, glm.vec3(1, 0, 0))
                glow = 0.85 + 0.2 * math.sin(t * 3.1 + it.phase)
                fm = glm.scale(m, glm.vec3(1.25))
                for mesh, mat in self.flask_model.parts:
                    self.draw(mesh, fm, mat.albedo, (0.8, 0.75, 0.7), spec=0.9, shininess=60)
                GL.glEnable(GL.GL_BLEND)                                          # the oil glowing in the glass
                self.draw(self.meshes["sphere"], glm.scale(glm.translate(fm, glm.vec3(0, 0.17, 0)), glm.vec3(0.3)),
                          "white", (0.3, 0.15, 0.04), (1.6 * glow, 0.75 * glow, 0.15 * glow), alpha=0.55)
                GL.glDisable(GL.GL_BLEND)

    def shadow_casters(self):
        """Everything that can block the lantern's light (the ground itself is left
        out: it is lit from close by, and its own bumps would only cause acne)."""
        out = []
        lp, far = self.player.lantern_pos, self.shadow.far
        for ch in self.world.shadow_chunks:             # only the map tiles the light can reach
            if ch.distance_to(lp) < far:
                out.append((ch.mesh, IDENTITY, ch.texture, ch.alpha_cutoff, ch.sway, (1, 1),
                            (ch.lo + ch.hi) * 0.5, glm.length(ch.hi - ch.lo) * 0.5))
        for p in self.world.props:
            if p.cast_shadow and not getattr(p, "hidden", False) and glm.length(p.centre - lp) < far + p.radius:
                for mesh, mat in p.model.parts:
                    out.append((mesh, p.matrix, mat.albedo, 0.0, 0.0, (1, 1), p.centre, p.radius))
        for m in self.world.door_matrices():
            if glm.length(glm.vec3(m[3]) - lp) < far + 4.0:
                out.append((self.world.door_mesh, m, "metal", 0.0, 0.0, (1, 1), glm.vec3(m[3]), 4.0))

        def add_parts(parts, skip_near=0.0):
            for pt in parts:
                if not isinstance(pt.mesh, str):                  # a cloth or an imported model's part
                    c = glm.vec3(pt.matrix[3])
                    if pt.alpha > 0.5 and (pt.matrix == IDENTITY or glm.length(c - lp) > skip_near + 0.6):
                        out.append((pt.mesh, pt.matrix, pt.texture, 0.0, 0.0, (1, 1),
                                    lp if pt.matrix == IDENTITY else c, 4.0))
                    continue
                d = glm.length(glm.vec3(pt.matrix[3]) - lp)
                if skip_near < d < far + 1.5 and pt.alpha > 0.5:
                    out.append((self.meshes[pt.mesh], pt.matrix, pt.texture, 0.0, 0.0, (1, 1),
                                glm.vec3(pt.matrix[3]), 1.0))
        if not self.camera.first_person or self.state == "title":
            add_parts(self.player_parts, skip_near=0.25)  # the wraith - but not the lantern itself
        if self.adam is not None:
            add_parts(self.adam.parts())
        if self.ride is not None:
            out += self.ride.shadow_casters(lp, far)
        for c in self.creatures:
            if c.active and c.fade > 0.5:
                add_parts(c.parts())
        return out

    def in_view(self, p, radius):
        """Rough test: is a sphere (p, radius) in front of the camera, inside its field of view?"""
        cam = self.camera
        to = p - cam.position
        d = glm.length(to)
        if d < radius:
            return True
        fwd = cam.compute_front()
        # the screen is wider than it is tall: allow ~65 degrees from the centre, plus the radius
        return glm.dot(to / d, fwd) > math.cos(math.radians(65) + math.asin(min(1.0, radius / d)))

    def draw_swoop_shadow(self):
        """PLANAR PROJECTED SHADOW of the swooping dragon: its parts drawn again through
        a shadow matrix that squashes them onto the ground along the moon's direction."""
        parts = self.scares.swoop_parts()
        if not parts:
            return
        sh = self.scene
        p = self.player.pos
        # under thick cloud the light comes mostly from above: a steep direction, tilted
        # a little towards the hidden moon, so the shadow lies under the dragon
        light = glm.normalize(glm.vec3(-MOON_DIR.x * 0.25, -1.0, -MOON_DIR.z * 0.25))
        flat = shadow_matrix(light, self.world.ground(p.x, p.z) + 0.05)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDepthFunc(GL.GL_ALWAYS)                 # on top of the ground (drawn right after it)
        sh.set_int("unlit", 1)
        sh.set_float("unlitBrightness", 0.0)
        for pt in parts:
            mesh = self.meshes[pt.mesh] if isinstance(pt.mesh, str) else pt.mesh
            self.draw(mesh, flat * pt.matrix, "white", (0, 0, 0), alpha=0.5)
        sh.set_int("unlit", 0)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

    def finish_ride(self):
        """The trailer has hit the buffer stop: on to the next chapter."""
        self.load_level(self.level_index + 1)
        self.state = "chapter"
        self.fade = 1.0
        self.fade_target = 0.0
        self.capture_mouse(False)

    def sound(self, name, volume=1.0, pos=None):
        """Play a sound effect (sounds.py); silently does nothing if sound is unavailable.
        With pos it is positional: quieter far away, panned left/right."""
        audio = getattr(self, "audio", None)
        if audio is not None:
            audio.play(name, volume, pos, self.camera.position, self.camera.yaw)

    def update_audio(self, dt):
        a = self.audio
        if a is None:
            return
        playing = self.state == "play"
        s = self.surge if playing else 0.0
        p = self.player
        # the wind: low and ominous underneath; now and then a swoosh of air passes by
        a.set_loop("wind", (0.16 + 0.22 * s) if self.state in ("play", "title", "paused", "talk") else 0.1, dt)
        in_water = self.world.in_water(p.pos.x, p.pos.z) if playing else False
        run_now = p.running > 0.5
        if playing and run_now and not in_water and not getattr(self, "_was_running", False):
            self.sound("swoosh", 0.3)                      # breaking into a run: a faint dash whoosh
        self._was_running = run_now
        # wading through water: sloshing with every stride (no air whoosh in water)
        self._slosh = getattr(self, "_slosh", 0.0) - dt * (1.6 if run_now else 1.0)
        if playing and in_water and p.moving > 0.5 and self._slosh <= 0:
            self._slosh = 0.55
            self.sound("slosh", 0.45)
        a.set_loop("drone", (0.22 + 0.35 * s) if playing else 0.0, dt, 0.5)
        a.set_loop("rumble", 0.55 * s, dt, 0.5)
        a.set_loop("cloth", (0.05 * p.moving + 0.08 * p.running) if playing else 0.0, dt, 4.0)   # silent when still
        if self.ride is not None and playing:                  # riding: wind and cape follow the speed
            v = self.ride.speed                                # (the ride's own sounds, Miro's picks 9 Dec)
            a.set_loop("wind", 0.0, dt)
            a.set_loop("drone", 0.0, dt)
            a.set_loop("rumble", 0.0, dt)
            # while the SPIRIT speaks the cart's noise sinks low, so its words come through (Miro, 10 Dec)
            d = 0.3 if a.voice.get_busy() else 1.0
            a.set_loop("cloth", (0.03 + 0.015 * v) * d, dt, 4.0)
            a.set_loop("ride_wind", (0.22 + 0.025 * v + 0.3 * s) * d, dt)
            a.set_loop("ride_rails", ((0.12 + 0.05 * v) if v > 0.5 else 0.0) * d, dt, 3.0)
            a.set_loop("ride_creak", 0.45 * min(1.0, v / 6.0) * d, dt, 2.0)
            a.set_loop("ride_hum", 0.7 * getattr(self.ride, "hum", 0.0) * d, dt, 0.8)
        else:
            for name in ("ride_wind", "ride_rails", "ride_creak", "ride_hum"):
                a.set_loop(name, 0.0, dt, 3.0)
        # fire: torches and braziers crackle when you are near one (the cart's torches on the ride)
        fire = 0.0
        if playing:
            for kind, q in self.world.point_lights:
                if kind in ("walltorch", "fire", "torch"):
                    d = glm.length(q - p.pos)
                    fire = max(fire, 1.0 / (1.0 + (d / 4.0) ** 2))
        a.set_loop("fire", 0.55 * fire, dt, 3.0)
        # inside the keep: a dark, echoing ambience; the outside wind is only a draught
        if self.keep is not None:
            a.set_loop("castle", 0.7 if playing else 0.25, dt, 0.5)
            a.set_loop("wind", 0.05, dt)
        else:
            a.set_loop("castle", 0.0, dt, 0.5)
        # a gust of real wind now and then
        self._gust = getattr(self, "_gust", 8.0) - dt
        if self._gust <= 0 and playing and self.keep is None and self.ride is None:   # (no gusts indoors or on the ride)
            self._gust = float(self.rng.uniform(14, 35))       # random, rare
            self.sound("gust", 0.22 + 0.2 * s)
        # ghosts whisper now and then when they are near
        self.whisper_timer -= dt
        if playing and self.whisper_timer <= 0:
            self.whisper_timer = float(self.rng.uniform(12, 30))  # rare and random, never a rhythm
            near = [c for c in self.creatures if c.active and c.fade > 0.5 and c.distance_to(p.pos) < 28]
            if near:
                c = min(near, key=lambda c: c.distance_to(p.pos))
                self.sound("whisper", 0.9, c.chest())

    def draw_props(self, props, minimap=False):
        """Imported models: textures with NORMAL MAPS and gloss maps."""
        if not props:
            return
        sh = self.scene
        far = 3.2 / max(self.env["fog_density"], 1e-3)          # past this, the fog hides everything
        eye = self._eye
        sh.set_int("glossInAlpha", 1)
        sh.set_int("normalTex", 5)
        for p in props:
            if getattr(p, "hidden", False) or (minimap and p.fog_scale < 1.0):
                continue
            if not minimap and glm.length(p.centre - eye) > far / p.fog_scale + p.radius:
                continue
            for mesh, mat in p.model.parts:
                sh.set_int("useNormalMap", 1 if mat.normal and not minimap else 0)
                if mat.normal:
                    GL.glActiveTexture(GL.GL_TEXTURE5)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, mat.normal)
                tint = (mat.tint[0] * p.tint[0], mat.tint[1] * p.tint[1], mat.tint[2] * p.tint[2])
                self.draw(mesh, p.matrix, mat.albedo, tint, spec=0.35, shininess=24, fog_scale=p.fog_scale)
        sh.set_int("glossInAlpha", 0)
        sh.set_int("useNormalMap", 0)

    def render_scene(self, view, proj, cam_pos, light, aspect):
        # ---- sky (drawn first, behind everything) --------------------------
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDepthFunc(GL.GL_LEQUAL)
        sk = self.sky
        self.set_scene_uniforms(sk, glm.mat4(glm.mat3(view)), proj, cam_pos, light)
        sk.set_vec3("cameraPos", cam_pos)
        sk.set_float("skyVisibility", self.env["sky_visibility"])
        sk.set_int("skyTex", 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex["sky_overcast"])
        self.sky_mesh.draw()
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDepthFunc(GL.GL_LESS)

        # ---- solid objects ----------------------------------------------------
        self.set_scene_uniforms(self.scene, view, proj, cam_pos, light)
        self.draw_world()
        if not self.camera.first_person or self.state == "title":
            self.draw_parts(self.player_parts)
        if self.adam is not None:
            self.draw_parts(self.adam.parts())
        if self.ride is not None:
            self.ride.draw_solid()

        # ---- see-through objects (BLENDING) -----------------------------------
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        w = self.world
        if w.water is not None:
            self.scene.set_vec2("uvOffset", self.time * 0.012, self.time * 0.007)
            if self.cfg.get("frozen"):                      # ICE: pale, cracked, glossy, still
                self.scene.set_vec2("uvOffset", 0, 0)
                self.draw(w.water, IDENTITY, "ice", (0.95, 1.0, 1.06), emission=(0.01, 0.015, 0.022),
                          alpha=0.95, spec=1.5, shininess=110)
            else:
                self.draw(w.water, IDENTITY, "water", (1.3, 1.6, 1.5), emission=(0.01, 0.025, 0.025),
                          alpha=0.82, spec=1.2, shininess=96)
            self.scene.set_vec2("uvOffset", 0, 0)
        self.scene.set_vec3("rimColor", (0.06, 0.06, 0.07))        # (no blue glow: dark shapes in the fog)
        for c in self.creatures:
            if c.active and c.fade > 0.01:
                self.draw_parts(c.parts())
        self.scene.set_vec3("rimColor", (0, 0, 0))
        if self.ride is not None:
            self.ride.draw_blended()
        GL.glDisable(GL.GL_BLEND)

        # ---- particles ----------------------------------------------------------
        ps = self.pshader
        ps.use()
        ps.set_mat4("view", view)
        ps.set_mat4("projection", proj)
        ps.set_vec3("viewPos", cam_pos)
        ps.set_vec3("fogColor", self.env["fog_color"])
        ps.set_float("fogDensity", self.env["fog_density"])
        ps.set_int("particleTex", 0)
        inv = glm.inverse(view)
        right = glm.vec3(inv[0])
        up = glm.vec3(inv[1])
        halos = []
        t = self.time
        if self.lantern_on():
            halos.append((tuple(self.player.lantern_pos), 0.9 + 0.05 * math.sin(t * 11), (1.0, 0.75, 0.4, 0.5)))
        for name, p in self.world.point_lights:
            if name == "lamp":
                b = self.scares.lamp_brightness(p)
                if b > 0.02:
                    halos.append((tuple(p), 1.5, (1.0, 0.55, 0.18, 0.45 * b)))
            elif name == "candle":
                halos.append((tuple(p), 0.7 + 0.05 * math.sin(t * 13), (1.0, 0.65, 0.3, 0.55)))
            elif name == "spirit":
                halos.append((tuple(p), 3.2 + 0.4 * math.sin(t * 1.1), (0.7, 0.95, 0.75, 0.35)))
            elif name == "walltorch":
                halos.append((tuple(p), 0.9 + 0.08 * math.sin(t * 13 + p.x), (1.0, 0.5, 0.12, 0.4)))
            elif name == "fire":
                halos.append((tuple(p), 2.6 + 0.2 * math.sin(t * 9), (1.0, 0.55, 0.2, 0.4)))
            elif name == "torch":
                k = self.ride.torch_power if self.ride else 1.0
                halos.append((tuple(p), (1.1 + 0.1 * math.sin(t * 13)) * k, (1.0, 0.5, 0.12, 0.38)))
            elif name == "cabin":
                halos.append((tuple(p + glm.vec3(0, 0, 1.1)), 1.6, (1.0, 0.6, 0.3, 0.4)))
            elif name == "gate_orb":
                col = (0.55, 0.75, 1.0, 0.5) if self.world.gate_unlocked else (1.0, 0.5, 0.2, 0.45)
                halos.append((tuple(p), 1.6, col))
        for i in self.lit:
            halos.append((tuple(self.flame_pos(i)), 1.3, (0.5, 0.75, 1.0, 0.55)))
        self.particles.draw(ps, self.tex["glow"], self.tex["smoke"], right, up, self.time, halos)

        # ---- falling snow (GPU points) --------------------------------------------
        self.snowfall.draw(view, proj, cam_pos, self.time, self.post.size[1], self.camera.fov, self.env,
                           self.player.lantern_pos, self.lantern_on(), self.cfg.get("snowfall", 0.0))

    def render_minimap(self, fbw, fbh, scale):
        """A second VIEWPORT in the top-right corner, looking straight down with
        an ORTHOGRAPHIC projection.  The scissor test limits glClear to that square."""
        size = int(200 * scale)
        x0, y0 = fbw - size - int(18 * scale), fbh - size - int(18 * scale)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glScissor(x0, y0, size, size)
        GL.glViewport(x0, y0, size, size)
        GL.glClearColor(0.02, 0.03, 0.03, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        p, cam, w = self.player, self.camera, self.world
        R = 32.0
        proj = glm.ortho(-R, R, -R, R, 1.0, 400.0)
        up = glm.vec3(math.sin(cam.yaw), 0, math.cos(cam.yaw))          # "forward" is up on the map
        view = glm.lookAt(p.pos + glm.vec3(0, 150, 0), p.pos, up)
        sh = self.scene
        self.set_scene_uniforms(sh, view, proj, p.pos + glm.vec3(0, 150, 0), self.flashlight())
        sh.set_int("unlit", 1)
        sh.set_int("occluderFade", 0)
        sh.set_float("unlitBrightness", 0.7)
        self.draw_world(minimap=True)

        GL.glDisable(GL.GL_DEPTH_TEST)                                     # markers on top
        sh.set_float("unlitBrightness", 0.0)
        top = glm.vec3(0, 40, 0)
        for i in self.lit:
            pulse = 0.7 + 0.3 * math.sin(self.time * 4)
            # flames outside the map are pinned to its edge, pointing the way
            fp = self.flame_pos(i)
            off = glm.vec3(fp.x - p.pos.x, 0, fp.z - p.pos.z)
            d = max(glm.length(off), 1e-3)
            pos = p.pos + (off / d * R * 0.88 if d > R * 0.88 else off)
            self.draw(self.meshes["sphere"], glm.scale(glm.translate(IDENTITY, pos + top), glm.vec3(3.9)),
                      "white", tint=(0.0, 0.0, 0.0))                  # a dark ring: seen on snow
            self.draw(self.meshes["sphere"], glm.scale(glm.translate(IDENTITY, pos + top + glm.vec3(0, 2, 0)),
                                                       glm.vec3(2.6)),
                      "white", emission=(2.0 * pulse, 2.0 * pulse, 2.0 * pulse))   # white (Miro, 10 Dec)
        # Chapter II: the hidden flames too, as in Chapter I (the riddles were hard to follow - Miro)
        mere_flames = [self.mere.flame_pos(n) for n in self.mere.names if n not in self.mere.broken] \
            if self.mere is not None else []
        for fp in mere_flames:
            pulse = 0.7 + 0.3 * math.sin(self.time * 4)
            off = glm.vec3(fp.x - p.pos.x, 0, fp.z - p.pos.z)
            d = max(glm.length(off), 1e-3)
            pos = p.pos + (off / d * R * 0.88 if d > R * 0.88 else off)
            self.draw(self.meshes["sphere"], glm.scale(glm.translate(IDENTITY, pos + top), glm.vec3(3.9)),
                      "white", tint=(0.0, 0.0, 0.0))                  # a dark ring: seen on snow
            self.draw(self.meshes["sphere"], glm.scale(glm.translate(IDENTITY, pos + top + glm.vec3(0, 2, 0)),
                                                       glm.vec3(2.6)),
                      "white", emission=(2.0 * pulse, 2.0 * pulse, 2.0 * pulse))   # white (Miro, 10 Dec)
        for it in w.items:
            if it.kind == "note" and not it.taken:
                self.draw(self.meshes["box"], glm.scale(glm.translate(IDENTITY, it.pos + top), glm.vec3(1.2)),
                          "white", emission=(0.8, 0.75, 0.6))
        gate_col = (0.4, 0.7, 1.0) if w.gate_unlocked else (0.7, 0.15, 0.1)
        self.draw(self.meshes["box"], glm.scale(glm.translate(IDENTITY, w.gate + top), glm.vec3(5.5, 1, 1.5)),
                  "white", emission=gate_col)
        arrow = glm.translate(IDENTITY, p.pos + top)
        arrow = glm.rotate(arrow, p.yaw, glm.vec3(0, 1, 0))
        arrow = glm.rotate(arrow, math.pi / 2, glm.vec3(1, 0, 0))           # cone points forward
        arrow = glm.translate(arrow, glm.vec3(0, -1.2, 0))
        self.draw(self.meshes["cone"], glm.scale(arrow, glm.vec3(2.0, 3.2, 2.0)), "white",
                  emission=(1.0, 0.25, 0.15))
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        sh.set_int("unlit", 0)
        return x0, y0, size

    def check_stuck(self, dt, fwd, right, before):
        """STUCK DETECTOR: a move key is held but the wraith hasn't moved for 0.35 s.
        Report why in the terminal, then nudge it to the nearest free spot."""
        p, w = self.player, self.world
        moved = math.hypot(p.pos.x - before.x, p.pos.z - before.z)
        if (fwd or right) and moved < p.WALK * dt * 0.05:
            self.stuck_time += dt
        else:
            self.stuck_time = 0.0
            return
        if self.stuck_time < 0.35:
            return
        self.stuck_time = 0.0
        # walking INTO a wall, a pillar or a corner is not being stuck: only act if the wraith
        # is somewhere it should not be (inside an obstacle, or with no floor under it)
        if all(map(math.isfinite, p.pos)):
            c = w.collide(glm.vec3(p.pos), 0.3)
            in_obstacle = abs(c.x - p.pos.x) + abs(c.z - p.pos.z) > 0.05
            floors = w.floors_at(p.pos.x, p.pos.z) if hasattr(w, "floors_at") else [p.pos.y]
            no_floor = not any(abs(f - p.pos.y) < 0.7 for f in floors)
            if not (in_obstacle or no_floor):
                return
        print(f"[stuck] at ({p.pos.x:.1f}, {p.pos.z:.1f})  finite={all(map(math.isfinite, p.pos))}  "
              f"state={self.state}  - nudging free")
        if not all(map(math.isfinite, p.pos)):
            p.pos = glm.vec3(w.spawn.x, w.walk_height(w.spawn.x, w.spawn.z), w.spawn.z)
            return
        for r in (0.6, 1.2, 2.0, 3.0):
            for k in range(12):
                a = k * math.pi / 6
                q = glm.vec3(p.pos.x + math.cos(a) * r, 0, p.pos.z + math.sin(a) * r)
                c = w.collide(q, 0.3)
                fl = w.floors_at(q.x, q.z) if hasattr(w, "floors_at") else [0.0]
                if abs(c.x - q.x) + abs(c.z - q.z) < 1e-3 and fl:       # free, and a floor to stand on
                    p.pos = glm.vec3(q.x, w.walk_height(q.x, q.z, p.pos.y), q.z)
                    return

    def map_landmarks(self):
        """(icon name, world position) of every landmark shown on the minimap."""
        w = self.world
        icon = getattr(w, "map_icon", {})
        out = [(icon.get(name, name), pos) for name, pos in getattr(w, "corner_spots", {}).items()]
        for name, (pos, _) in getattr(w, "landmark_spots", {}).items():
            if name in ("shrine", "arch"):
                out.append((name, pos))
        if getattr(w, "gate", None) is not None and self.ride is None:
            out.append(("gate", w.gate))
        return out

    def draw_map_icons(self, h, x0, y0, size, sc):
        """Landmark SYMBOLS over the minimap.  The map turns with the camera, so each
        landmark's offset from the player is projected on the camera's right and
        forward directions (a 2D rotation) and scaled from metres to pixels."""
        if self.state != "play" or self.ride is not None:
            return
        p, yaw, R = self.player.pos, self.camera.yaw, 32.0
        fwd = (math.sin(yaw), math.cos(yaw))
        right = (-math.cos(yaw), math.sin(yaw))
        cx, cy = x0 + size / 2, y0 + size / 2
        icon = 15 * sc
        for name, pos in self.map_landmarks():
            ox, oz = pos.x - p.x, pos.z - p.z
            u = (ox * right[0] + oz * right[1]) / R             # -1..1 across the map
            v = (ox * fwd[0] + oz * fwd[1]) / R                 # -1..1 up the map
            if abs(u) > 0.88 or abs(v) > 0.88:
                continue                                        # off the map
            self.map_icons.draw(h, name, cx + u * size / 2, cy + v * size / 2, icon)

    def render(self):
        fbw, fbh = glfw.get_framebuffer_size(self.window)
        ww, _ = glfw.get_window_size(self.window)
        scale = fbw / max(1, ww)
        if fbw == 0 or fbh == 0:
            return
        # 0) shadow pass: the lantern's cube map of distances
        self.player_parts = self.player.parts()          # also moves the lantern to this frame's swing
        if self.lantern_on():
            self.shadow.render(self.player.lantern_pos, self.shadow_casters(), self.tex, self.time)
        else:
            self.shadow.active = False

        # 1) the 3D scene goes into an off-screen texture (smaller than the window = faster)
        self.post.resize(fbw * self.render_scale, fbh * self.render_scale)
        self.post.begin()
        self.compute_env()
        fog = self.env["fog_color"]
        GL.glClearColor(fog[0], fog[1], fog[2], 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)

        aspect = fbw / fbh
        cam = self.camera
        light = self.flashlight()
        if self.state == "title":
            light = (False, self.player.torch_tip, self.player.forward(), 12, 19, 24, 1.0)
        self.render_scene(cam.view_matrix(), cam.projection(aspect), cam.position, light, aspect)

        # 2) colour grading, vignette, film grain -> onto the screen
        look = dict(self.env["look"])
        self.fear = getattr(self, "fear", 0.0)
        look["fear"] = 0.7 * min(1.0, self.fear) if self.state == "play" else 0.0
        self.post.end(fbw, fbh, self.time, look)

        # 3) minimap and HUD on top, at full resolution, not graded
        minimap = None
        if self.state in ("play", "note", "paused", "talk") and self.ride is None:
            minimap = self.render_minimap(fbw, fbh, scale)
        self.render_hud(fbw, fbh, scale, minimap)

    # ==================================================================
    # HUD + menus
    # ==================================================================
    def render_hud(self, W, H, sc, minimap):
        h = self.hud
        h.begin(W, H, sc)
        s = self.state
        cfg = self.cfg
        if self.show_info:
            iw, ih = self.post.size
            h.text(f"{self.fps:.0f} FPS   python {self.cpu_ms:.1f} ms   3D at {iw}x{ih} "
                   f"(scale {self.render_scale:.2f}, [ and ] to change)", 12 * sc, H / 2, 14, (1, 1, 0.6, 0.95))

        if s in ("play", "note", "paused", "talk"):
            p = self.player
            # danger: darkness creeping in from the screen edges
            if getattr(self, "danger", 0) > 0:
                # the darkness closes in from the edges, pulsing with the heartbeat
                beat = 0.75 + 0.25 * abs(math.sin(self.time * (3 + 5 * self.danger)))
                h.fullscreen("vignette", (0.0, 0.01, 0.03, min(0.8, self.danger * 0.95) * beat))
            if getattr(self, "hit_flash", 0) > 0:                   # a Harvester struck: the dark slams in
                h.fullscreen("vignette", (0.0, 0.0, 0.0, min(1.0, self.hit_flash * 1.3)))
                h.rect(0, 0, W, H, (0.0, 0.0, 0.0, 0.55 * self.hit_flash))
            pad = 24 * sc
            film = self.ride is not None                           # the ride is a film: no game HUD
            # chapter + keys (top left)
            if not film:
                h.text(f"{cfg['name']}  -  {cfg['subtitle']}", pad, H - pad - 22 * sc, 15,
                       (0.85, 0.85, 0.85, 0.85))
            need = self.flames_needed if self.ride is None else 0
            ix = pad
            for i in range(need):
                got = i < self.flames_taken
                col = (0.55, 0.8, 1.0, 1.0) if got else (0.4, 0.4, 0.45, 0.45)
                h.image(self.tex["glow"], ix - 6 * sc, H - pad - 70 * sc, 30 * sc, 44 * sc, col)
                h.image(self.tex["glow"], ix + 1 * sc, H - pad - 64 * sc, 16 * sc, 24 * sc,
                        (1, 1, 1, 0.9) if got else (0.6, 0.6, 0.6, 0.3))
                ix += 28 * sc
            if self.ride is None:
                h.text("SOUL FLAMES", ix + 8 * sc, H - pad - 60 * sc, 15, (0.7, 0.85, 1.0, 0.9))
            # lantern OIL (bottom left): a thin amber bar that dims and flickers red when low
            bw, bh = (220 if not film else 0) * sc, 12 * sc
            bx, by = pad, pad + 26 * sc
            b = p.battery / 100
            if b > 0.3:
                col = (1.0, 0.68, 0.22, 0.9)
            else:
                flick = 0.6 + 0.4 * abs(math.sin(self.time * 6))
                col = (0.95, 0.3, 0.12, 0.95 * flick)
            if not film:
                h.rect(bx, by, bw, bh, (0.05, 0.03, 0.01, 0.55))
                h.rect(bx + 2 * sc, by + 2 * sc, (bw - 4 * sc) * b, bh - 4 * sc, col)
                h.frame(bx, by, bw, bh, (0.75, 0.6, 0.4, 0.55), max(1, int(1 * sc)))
                state = "lit" if (p.light_on and p.battery > 0) else "dark"
                h.text(f"LANTERN OIL  {int(p.battery)}%   ({state})", bx, by + bh + 6 * sc, 13, (0.95, 0.85, 0.7, 0.85))
                h.rect(bx, pad, bw * p.stamina / 100, 5 * sc, (0.7, 0.75, 0.9, 0.6))   # stamina
                h.rect(W / 2 - 2 * sc, H / 2 - 2 * sc, 4 * sc, 4 * sc, (1, 1, 1, 0.35))   # crosshair
            else:
                # CINEMA BARS: black bands top and bottom (a 2.35 : 1 film frame)
                bar = H * 0.12 * self.ride.bars
                h.rect(0, 0, W, bar, (0, 0, 0, 1))
                h.rect(0, H - bar, W, bar, (0, 0, 0, 1))
            # minimap frame + label
            if minimap:
                x0, y0, size = minimap
                h.frame(x0, y0, size, size, (0.75, 0.7, 0.6, 0.8), max(1, int(2 * sc)))
                h.text("MAP", x0 + size / 2, y0 - 22 * sc, 12,
                       (0.8, 0.8, 0.8, 0.7), anchor="center")
                self.draw_map_icons(h, x0, y0, size, sc)
            # prompts + messages
            # the current RIDDLE stays on screen (small), so you can read it while you run
            riddle = None
            if s == "play" and self.mere is not None and self.mere.target() is not None:
                riddle = self.mere.riddle_text()
            elif s == "play" and self.keep is not None and self.keep.finale is None:
                riddle = self.keep.riddle_text()
            if riddle and self.level_time > 20:
                h.text(riddle, pad, H - pad - 110 * sc, 13, (0.72, 0.86, 1.0, 0.75), kind="note", wrap=48)
            if s == "play" and self.keep is not None and self.keep.waiting_for_choice():
                h.rect(0, H * 0.12, W, H * 0.2, (0, 0, 0, 0.55))
                h.text(keep.CHOICE_TEXT, W / 2, H * 0.2, 22, (0.9, 0.95, 0.85, 1), kind="note", anchor="center",
                       wrap=80, align="center")
                h.text("Press  1  or  2  to choose", W / 2, H * 0.14, 20,
                       (0.92, 0.9, 0.85, 0.55 + 0.45 * math.sin(self.time * 3)), anchor="center")
            if s == "play" and self.nearby_note() is not None:
                h.text("Press  E  to read", W / 2, H * 0.28, 20, (1, 0.95, 0.8, 0.95), anchor="center")
            if getattr(self, "frost", 0) > 0.01:                     # cold creeping in from the edges
                h.fullscreen("vignette", (0.75, 0.85, 1.0, min(1.0, self.frost)))
            if self.caption is not None:                               # the spirit speaks (subtitles)
                text, left = self.caption
                a = min(1.0, left, getattr(self, "caption_total", 7.0) - left + 0.2)
                y_sub = H * 0.05 if self.ride is not None else H * 0.1      # in the film: inside the lower bar
                h.text(text, W / 2, y_sub, 25, (0.92, 0.88, 0.8, a), anchor="center", kind="note", wrap=88, align="center")
            y = H * 0.78
            for text, left in self.messages:
                a = min(1.0, left)
                h.text(text, W / 2, y, 20, (1.0, 0.95, 0.85, a), anchor="center", kind="note")
                y -= 34 * sc
            if self.level_time < 6 and s == "play":
                a = min(1.0, 6 - self.level_time)
                h.text(cfg["objective"], W / 2, H * 0.16, 18, (0.95, 0.9, 0.8, a), anchor="center", kind="note")
            # ---- talking to the greater spirit (spirit.py) ----
            sp = self.spirit
            if sp is not None and self.ride is None:
                if 6 < self.level_time < 14 and s == "play" and self.level_index != 1:
                    a = min(1.0, self.level_time - 6, 14 - self.level_time)
                    h.text("Hold  T  to speak to the spirit      ENTER  to write to it", W / 2, H * 0.16, 16,
                           (0.8, 0.88, 1.0, 0.85 * a), anchor="center", kind="note")
                if sp.listening:
                    lv = min(1.0, sp.level)
                    h.text("The spirit listens...", W / 2, H * 0.24, 22, (0.8, 0.9, 1.0, 0.95), anchor="center", kind="note")
                    h.rect(W / 2 - 90 * sc, H * 0.24 - 16 * sc, 180 * sc, 4 * sc, (1, 1, 1, 0.15))
                    h.rect(W / 2 - 90 * sc, H * 0.24 - 16 * sc, 180 * sc * lv, 4 * sc, (0.8, 0.9, 1.0, 0.7))
                elif sp.busy and self.caption is None and not self.spirit_said:
                    dots = "." * (1 + int(self.time * 2.5) % 3)
                    h.text("The roots stir" + dots, W / 2, H * 0.24, 20, (0.75, 0.85, 1.0, 0.8), anchor="center", kind="note")
                if getattr(self, "heard_timer", 0) > 0:
                    a = min(1.0, self.heard_timer)
                    h.text("\u201c" + self.heard_line + "\u201d", W / 2, H * 0.29, 16, (0.95, 0.9, 0.8, 0.7 * a),
                           anchor="center", kind="note", wrap=80, align="center")
            if s == "talk":
                h.rect(W * 0.18, H * 0.22, W * 0.64, 70 * sc, (0, 0, 0, 0.6))
                h.frame(W * 0.18, H * 0.22, W * 0.64, 70 * sc, (0.7, 0.8, 1.0, 0.5), max(1, int(1 * sc)))
                cursor = "|" if int(self.time * 2) % 2 == 0 else " "
                h.text("Speak unto the spirit:", W * 0.2, H * 0.22 + 46 * sc, 14, (0.7, 0.8, 1.0, 0.8), kind="note")
                h.text(self.typing + cursor, W * 0.2, H * 0.22 + 14 * sc, 20, (0.95, 0.95, 0.92, 1), kind="note")
                h.text("ENTER  send      ESC  cancel", W / 2, H * 0.22 - 22 * sc, 13, (0.8, 0.8, 0.8, 0.7), anchor="center")

        if s == "note":
            pw, ph_ = min(W * 0.62, 760 * sc), min(H * 0.7, 560 * sc)
            px, py = (W - pw) / 2, (H - ph_) / 2
            h.rect(0, 0, W, H, (0, 0, 0, 0.55))
            h.image(self.tex["paper"], px, py, pw, ph_, (1, 1, 1, 1))
            h.rect(px, py, pw, ph_, (0.95, 0.9, 0.78, 0.82))                 # faded paper
            tw, th = h.text_size(self.note_text, 22, "note", wrap=46)
            h.text(self.note_text, W / 2, py + ph_ / 2 - th / 2, 22, (0.15, 0.1, 0.08, 1), kind="note",
                   anchor="center", wrap=46, shadow=False)
            h.text("ENTER to close", W / 2, py + 14 * sc, 14, (0.3, 0.25, 0.2, 0.9), anchor="center", shadow=False)

        elif s == "paused":
            h.rect(0, 0, W, H, (0, 0, 0, 0.6))
            h.text("PAUSED", W / 2, H * 0.6, 56, (0.86, 0.82, 0.74, 1), kind="title", anchor="center")
            h.text("ESC  resume        R  restart chapter        Q  quit", W / 2, H * 0.45, 18,
                   (0.9, 0.9, 0.9, 0.9), anchor="center")
            h.text("F flashlight   E read   V camera   B beam   SHIFT run   SCROLL zoom", W / 2, H * 0.38, 15,
                   (0.7, 0.7, 0.7, 0.9), anchor="center")

        elif s == "title":
            h.rect(0, 0, W, H, (0, 0, 0, 0.25))
            flick = 0.85 + 0.15 * math.sin(self.time * 13) * math.sin(self.time * 3.1)
            h.text(TITLE.upper(), W / 2 + 2, H * 0.6 - 3, 78, (0, 0, 0, 0.7), kind="title", anchor="center")
            h.text(TITLE.upper(), W / 2, H * 0.6, 78, (0.86 * flick, 0.82 * flick, 0.74 * flick, 1),
                   kind="title", anchor="center")
            h.rect(W / 2 - 170, H * 0.555, 340, 1.5, (0.55, 0.12, 0.08, 0.8))
            h.text("a short horror story in three chapters", W / 2, H * 0.515, 24, (0.78, 0.75, 0.7, 0.9),
                   kind="italic", anchor="center")
            a = 0.5 + 0.5 * math.sin(self.time * 3)
            h.text("Press Enter to begin", W / 2, H * 0.3, 26, (0.92, 0.9, 0.85, a), kind="italic", anchor="center")
            h.text("Esc to quit", W / 2, H * 0.25, 17, (0.65, 0.63, 0.6, 0.7), kind="italic", anchor="center")

        elif s == "intro":
            h.rect(0, 0, W, H, (0, 0, 0, 0.88))
            h.text(INTRO, W / 2, H * 0.32, 27, (0.9, 0.88, 0.82, 1), kind="note", anchor="center",
                   wrap=58, align="center")
            h.text("Press Enter", W / 2, H * 0.12, 19, (0.7, 0.7, 0.7, 0.5 + 0.5 * math.sin(self.time * 3)),
                   kind="italic", anchor="center")

        elif s == "chapter":
            h.rect(0, 0, W, H, (0, 0, 0, 0.78))
            h.text(cfg["name"].upper(), W / 2, H * 0.63, 26, (0.68, 0.14, 0.1, 1), kind="title", anchor="center")
            h.text(cfg["subtitle"].upper(), W / 2, H * 0.53, 54, (0.86, 0.82, 0.74, 1), kind="title", anchor="center")
            h.rect(W / 2 - 120, H * 0.485, 240, 1.5, (0.55, 0.12, 0.08, 0.8))
            h.text(cfg["objective"], W / 2, H * 0.41, 26, (0.9, 0.88, 0.82, 1), kind="note", anchor="center")
            h.text(cfg["hint"], W / 2, H * 0.34, 16, (0.75, 0.75, 0.75, 1), anchor="center")
            if self.rewards:
                names = {"wick": "Everburning Wick (oil lasts longer)", "lens": "Old Lantern Lens (wider beam)",
                         "map": "Ranger's Map (keys on minimap)", "ring": "Elinor's Ring"}
                h.text("Carrying:  " + "   +   ".join(names.get(r, r) for r in sorted(self.rewards)), W / 2, H * 0.27,
                       15, (1.0, 0.85, 0.5, 0.9), anchor="center")
            h.text("Press Enter", W / 2, H * 0.15, 22, (0.92, 0.9, 0.85, 0.5 + 0.5 * math.sin(self.time * 3)),
                   kind="italic", anchor="center")

        elif s == "level_done":
            r = cfg["reward"]
            h.rect(0, 0, W, H, (0, 0, 0, 0.8))
            h.text(f"{cfg['name']} complete".upper(), W / 2, H * 0.68, 24, (0.68, 0.14, 0.1, 1), kind="title",
                   anchor="center")
            h.text(r["title"].upper(), W / 2, H * 0.56, 48, (0.95, 0.8, 0.45, 1), kind="title", anchor="center")
            h.text(r["text"], W / 2, H * 0.4, 25, (0.92, 0.9, 0.85, 1), kind="note", anchor="center",
                   align="center")
            h.text(f"Time: {int(self.level_time // 60)}:{int(self.level_time % 60):02d}", W / 2, H * 0.3, 16,
                   (0.7, 0.7, 0.7, 1), anchor="center")
            h.text("Press Enter to go deeper", W / 2, H * 0.15, 22,
                   (0.92, 0.9, 0.85, 0.5 + 0.5 * math.sin(self.time * 3)), kind="italic", anchor="center")

        elif s == "caught":
            h.rect(0, 0, W, H, (0.25 + 0.6 * self.caught_flash, 0, 0, 0.75))
            h.text("IT FOUND YOU", W / 2, H * 0.55, 80, (0.85, 0.08, 0.05, 1), kind="title", anchor="center")
            h.text("Press Enter to try this chapter again", W / 2, H * 0.38, 24, (0.9, 0.9, 0.9, 1),
                   kind="italic", anchor="center")

        elif s == "ending":
            h.rect(0, 0, W, H, (0, 0, 0, 0.85))
            h.text(self.ending_title.upper(), W / 2, H * 0.8, 48, (0.86, 0.82, 0.74, 1), kind="title", anchor="center")
            h.text(self.ending_text, W / 2, H * 0.38, 22, (0.9, 0.88, 0.82, 1), kind="note", anchor="center",
                   wrap=64, align="center")
            t = self.end_time
            h.text(f"Total time {int(t // 60)}:{int(t % 60):02d}",
                   W / 2, H * 0.28, 17, (0.75, 0.75, 0.75, 1), anchor="center")
            h.text("THE END", W / 2, H * 0.16, 34, (0.68, 0.14, 0.1, 1), kind="title", anchor="center")

        if self.fade > 0.01:
            h.rect(0, 0, W, H, (0, 0, 0, self.fade))
        h.end()

    # ==================================================================
    def frame(self, dt):
        import time as _t
        t0 = _t.perf_counter()
        self.capture_mouse(self.state == "play" and not self.selftest)
        # a hitch of up to 0.1 s no longer slows the world down: the wraith keeps its real
        # walking speed even when a frame is late (it looked like walking "slower" - Miro, 10 Dec)
        self.update(min(dt, 0.1))
        self.update_audio(min(dt, 0.1))
        self.render()
        spent = (_t.perf_counter() - t0) * 1000
        self.cpu_ms = self.cpu_ms * 0.9 + spent * 0.1
        if dt > 0.08 and self.state == "play" and not self.selftest:     # report a hitch (helps to find it)
            print(f"[slow frame] {dt * 1000:.0f} ms  (game code {spent:.0f} ms)  t={self.time:.1f}s")
        self._fps_frames += 1
        self._fps_time += dt
        if self._fps_time >= 0.5:
            self.fps = self._fps_frames / self._fps_time
            self._fps_frames, self._fps_time = 0, 0.0

    def screenshot(self, path):
        from PIL import Image
        w, h = glfw.get_framebuffer_size(self.window)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        data = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        Image.fromarray(np.flipud(img).copy()).save(path)


# ======================================================================
def run():
    window = create_window(1280, 720, "The Hollow Woods")
    game = Game(window)
    if "--chapter" in sys.argv:                 # testing: python3 main.py --chapter 3  (0=I, 1=ride, 2=II, 3=III)
        n = int(sys.argv[sys.argv.index("--chapter") + 1])
        game.load_level(n)
        game.state = "chapter"
        game.fade = 1.0
    last = glfw.get_time()
    recent = []
    while not glfw.window_should_close(window):
        now = glfw.get_time()
        raw, last = now - last, now
        # FRAME-TIME SMOOTHING: the screen shows a new picture at a steady rate, but the
        # measured time between frames jitters (4 ms, then 13 ms...).  Moving by the raw
        # time gives uneven steps = visible stutter.  Use the average of the last 8 frames
        # (a real hitch over 0.1 s still goes through at once).
        recent = (recent + [min(raw, 0.1)])[-8:]
        dt = raw if raw > 0.1 else sum(recent) / len(recent)
        glfw.poll_events()                      # read the keys right before using them
        game.frame(dt)
        glfw.swap_buffers(window)
    glfw.terminate()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        import selftest
        selftest.main()
    else:
        run()
