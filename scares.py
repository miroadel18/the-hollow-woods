"""scares.py - scripted moments that make the world feel alive (and hostile).

  * DRAGON SWOOP - once per chapter a dragon dives low over the player, along a
    Bezier curve, with its SHADOW sweeping over the ground.  The shadow is a
    PLANAR PROJECTED SHADOW: the dragon's own model drawn a second time through
    a "shadow matrix" that flattens every vertex onto the ground plane along the
    moon's direction, in a dark, see-through colour.
  * LAMPS DIE - when a fog surge rolls in, the path lamps go out one by one,
    nearest first, and light up again when the fog thins.
  * WATCHING STATUES - a hooded statue that you are not looking at turns to
    face you.  Look back, and it is staring at you.
  * RATTLING GATE - reach the gate without all the flames and it shakes violently.
"""
import math

import glm
import numpy as np

from characters import Dragon

IDENTITY = glm.mat4(1.0)


def shadow_matrix(light_dir, plane_y):
    """Projects any point onto the plane y = plane_y along the direction light_dir
    (the direction the light TRAVELS).  p' = p - light_dir * (p.y - plane_y) / light_dir.y"""
    lx, ly, lz = light_dir.x, light_dir.y, light_dir.z
    m = glm.mat4(1.0)
    # glm matrices are indexed [column][row]
    m[1][0] = -lx / ly
    m[1][1] = 0.0
    m[1][2] = -lz / ly
    m[3][0] = lx / ly * plane_y
    m[3][1] = plane_y
    m[3][2] = lz / ly * plane_y
    return m


class Scares:
    def __init__(self, game):
        self.game = game
        self.swoop = None                    # the swooping dragon (while it flies)
        self.swoop_done = False
        self.swoop_t = 0.0
        self.lamp_level = {}                 # lamp index -> 0 (dark) .. 1 (lit)
        self.lamp_target = {}
        self.lamp_delay = {}
        self.rattle_cooldown = 0.0
        self.statue_turns = 0

    # ------------------------------------------------------------------
    def update(self, dt):
        g = self.game
        if g.state != "play":
            return
        self._update_swoop(dt)
        self._update_lamps(dt)
        self._update_statues()
        self._update_gate(dt)

    # ---- dragon swoop ---------------------------------------------------
    def start_swoop(self, target=None, fwd=None):
        """target: the point to fly low over (default: the player); fwd: the general direction."""
        g, p = self.game, self.game.player
        if fwd is None:
            fwd = glm.vec3(math.sin(g.camera.yaw), 0, math.cos(g.camera.yaw))
        fwd = glm.normalize(glm.vec3(fwd.x, 0, fwd.z))
        at = glm.vec3(target) if target is not None else glm.vec3(p.pos)
        ground = at.y if target is not None else g.world.ground(p.pos.x, p.pos.z)
        self.a = at + fwd * -90 + glm.vec3(0, 34, 0) + glm.vec3(fwd.z, 0, -fwd.x) * 20
        self.e = at + fwd * 130 + glm.vec3(0, 40, 0) - glm.vec3(fwd.z, 0, -fwd.x) * 15
        low = glm.vec3(at.x, ground + 11.0, at.z)
        self.c = (low - 0.25 * self.a - 0.25 * self.e) / 0.5             # so the curve passes 11 m above you
        self.swoop = Dragon(p.pos, 1, 0, 0, 0.0, 0.85)
        self.swoop_t = 0.0
        self.swoop_done = True
        g.say("Something huge passes overhead...", 3.0)
        g.sound("ride_roar" if g.ride is not None else "roar")

    def _bezier(self, u):
        a, c, e = self.a, self.c, self.e
        return a * (1 - u) ** 2 + c * 2 * u * (1 - u) + e * u * u

    def _update_swoop(self, dt):
        g = self.game
        if not self.swoop_done and g.cfg.get("swoop", True) and (
                g.flames_taken >= 1 or g.level_time > 75):
            self.start_swoop()
        if self.swoop is None:
            return
        self.swoop_t += dt
        u = self.swoop_t / 4.6
        if u >= 1.0:
            self.swoop = None
            return
        d = self.swoop
        d.time += dt * 1.6                                   # faster wing beats
        d.pos = self._bezier(u)
        v = self._bezier(min(1.0, u + 0.01)) - d.pos
        d.heading = math.atan2(v.x, v.z)
        d.bank = 0.25 * math.sin(u * math.pi * 2)
        close = glm.length(d.pos - g.player.pos)
        g.camera.shake = max(g.camera.shake, max(0.0, 1.2 - close / 25.0))

    def swoop_parts(self):
        return self.swoop.parts(0.35) if self.swoop is not None else []     # less fog: a dark silhouette

    # ---- lamps -----------------------------------------------------------
    def lamps(self):
        return [p for name, p in self.game.world.point_lights if name == "lamp"]

    def _update_lamps(self, dt):
        g = self.game
        lamps = self.lamps()
        dark = g.surge_target > 0.5
        order = sorted(range(len(lamps)), key=lambda i: glm.length(lamps[i] - g.player.pos))
        for rank, i in enumerate(order):
            want = 0.0 if dark else 1.0
            if self.lamp_target.get(i, 1.0) != want:
                self.lamp_target[i] = want
                self.lamp_delay[i] = rank * 0.7                      # one after another
            if self.lamp_delay.get(i, 0) > 0:
                self.lamp_delay[i] -= dt
                continue
            lvl = self.lamp_level.get(i, 1.0)
            target = self.lamp_target.get(i, 1.0)
            if target < lvl:                                         # dying: a few last flickers
                lvl = max(0.0, lvl - dt * 1.2) if g.rng.random() > 0.04 else min(1.0, lvl + 0.25)
                if lvl < 0.05 and self.lamp_level.get(i, 1.0) >= 0.05:
                    g.sound("pop", 0.7, lamps[i])
                    g.particles.emit(lamps[i], 18, (0.1, 0.1, 0.1), (0, 0.4, 0), (0.8, 0.6, 0.8),
                                     (1.0, 0.7, 0.3, 0.9), 0.6, 0.04)
            else:
                lvl = min(1.0, lvl + dt * 0.8)
            self.lamp_level[i] = lvl

    def lamp_brightness(self, p):
        """Brightness 0..1 of the lamp at position p."""
        for i, q in enumerate(self.lamps()):
            if glm.length(q - p) < 0.01:
                return self.lamp_level.get(i, 1.0)
        return 1.0

    # ---- statues -----------------------------------------------------------
    def _update_statues(self):
        g, p = self.game, self.game.player
        cam_fwd = glm.vec3(math.sin(g.camera.yaw), 0, math.cos(g.camera.yaw))
        for prop in g.world.props:
            if prop.model.name != "old statue" or prop.pos is None:
                continue
            to = glm.vec3(p.pos.x - prop.pos.x, 0, p.pos.z - prop.pos.z)
            dist = glm.length(to)
            if dist > 30 or dist < 5:
                continue
            seen = glm.dot(-to / dist, cam_fwd) > math.cos(math.radians(55))   # inside your view?
            want = math.atan2(to.x, to.z)
            diff = (want - prop.yaw + math.pi) % (2 * math.pi) - math.pi
            if not seen and abs(diff) > 0.15:
                prop.yaw = want                                     # it turned while you looked away
                m = glm.translate(IDENTITY, prop.pos)
                m = glm.rotate(m, prop.yaw, glm.vec3(0, 1, 0))
                prop.matrix = glm.scale(m, glm.vec3(prop.scale))
                self.statue_turns += 1

    # ---- the gate ----------------------------------------------------------
    def _update_gate(self, dt):
        g, w = self.game, self.game.world
        self.rattle_cooldown = max(0.0, self.rattle_cooldown - dt)
        t = getattr(self, "_rattle_t", 0.0)
        if t > 0:
            self._rattle_t = t - dt
            w.gate_rattle = 0.06 * math.sin(t * 55) * min(1.0, t)
        else:
            w.gate_rattle = 0.0
        if w.gate_unlocked or self.rattle_cooldown > 0:
            return
        if glm.length(w.gate - g.player.pos) < 14:
            self._rattle_t = 1.6
            self.rattle_cooldown = 25.0
            g.camera.shake = max(g.camera.shake, 0.6)
            g.say("The gate shudders... it will not open. Not yet.", 3.5)
            g.sound("gate", 1.0, w.gate)
