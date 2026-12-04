"""particles.py - fireflies, key sparkles, creature smoke, water splashes.

Each particle is a BILLBOARD: a small square that always faces the camera.
Every frame the CPU computes the 4 corners of every square with numpy:

    corner = centre  +/- camera_right * size  +/- camera_up * size

and uploads them into one dynamic vertex buffer.  Two blending modes:
    ADDITIVE  glBlendFunc(GL_SRC_ALPHA, GL_ONE)                 -> glowing lights
    ALPHA     glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)  -> dark smoke
"""
import ctypes

import numpy as np
from OpenGL import GL

MAX = 3000
FLOATS = 9          # position (3)  colour rgba (4)  texture coordinate (2)


class ParticleSystem:
    def __init__(self, rng):
        self.rng = rng
        self.pos = np.zeros((0, 3))
        self.vel = np.zeros((0, 3))
        self.col = np.zeros((0, 4))
        self.life = np.zeros(0)         # seconds left
        self.max_life = np.ones(0)
        self.size = np.zeros(0)
        self.additive = np.zeros(0, bool)
        self.fireflies = None           # persistent swarm (dict of arrays)

        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, MAX * 6 * FLOATS * 4, None, GL.GL_DYNAMIC_DRAW)
        stride = FLOATS * 4
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(28))
        GL.glEnableVertexAttribArray(2)
        GL.glBindVertexArray(0)

    # ------------------------------------------------------------------
    def emit(self, pos, count, spread, vel, vel_spread, color, life, size, additive=True):
        n = count
        r = self.rng
        p = np.asarray(pos, float) + (r.random((n, 3)) - 0.5) * 2 * np.asarray(spread, float)
        v = np.asarray(vel, float) + (r.random((n, 3)) - 0.5) * 2 * np.asarray(vel_spread, float)
        lf = life * (0.6 + 0.8 * r.random(n))
        self.pos = np.vstack([self.pos, p])
        self.vel = np.vstack([self.vel, v])
        self.col = np.vstack([self.col, np.tile(color, (n, 1))])
        self.life = np.concatenate([self.life, lf])
        self.max_life = np.concatenate([self.max_life, lf])
        self.size = np.concatenate([self.size, size * (0.7 + 0.6 * r.random(n))])
        self.additive = np.concatenate([self.additive, np.full(n, additive)])
        if len(self.life) > MAX - 400:              # keep the newest particles
            keep = slice(len(self.life) - (MAX - 400), None)
            for name in ("pos", "vel", "col", "life", "max_life", "size", "additive"):
                setattr(self, name, getattr(self, name)[keep])

    def set_fireflies(self, count, color, center, world):
        r = self.rng
        a = r.uniform(0, 2 * np.pi, count)
        d = r.uniform(3, 30, count)
        p = np.column_stack([center[0] + np.sin(a) * d, np.zeros(count), center[2] + np.cos(a) * d])
        p[:, 1] = world.height(p[:, 0], p[:, 2]) + r.uniform(0.4, 3.0, count)
        self.fireflies = dict(pos=p, phase=r.uniform(0, 100, count), speed=r.uniform(0.3, 1.0, count),
                              color=np.array(color, float))

    def update(self, dt, t, player_pos, world):
        if len(self.life):
            self.life -= dt
            alive = self.life > 0
            for name in ("pos", "vel", "col", "life", "max_life", "size", "additive"):
                setattr(self, name, getattr(self, name)[alive])
            self.pos += self.vel * dt
        ff = self.fireflies
        if ff is not None:
            ph, sp = ff["phase"], ff["speed"]
            drift = np.column_stack([np.sin(t * sp + ph), np.sin(t * sp * 1.3 + ph * 2) * 0.4,
                                     np.cos(t * sp * 0.8 + ph)])
            ff["pos"] += drift * dt * 0.8
            # fireflies too far from the player move to a new spot near the player
            px, pz = player_pos[0], player_pos[2]
            far = (ff["pos"][:, 0] - px) ** 2 + (ff["pos"][:, 2] - pz) ** 2 > 34 ** 2
            n = int(far.sum())
            if n:
                a = self.rng.uniform(0, 2 * np.pi, n)
                d = self.rng.uniform(15, 30, n)
                x, z = px + np.sin(a) * d, pz + np.cos(a) * d
                ff["pos"][far] = np.column_stack([x, world.height(x, z) + self.rng.uniform(0.4, 3, n), z])

    # ------------------------------------------------------------------
    def _build(self, pos, col, size, right, up):
        n = len(pos)
        if n == 0:
            return None
        r = right[None, :] * size[:, None]
        u = up[None, :] * size[:, None]
        corners = [pos - r - u, pos + r - u, pos + r + u, pos - r - u, pos + r + u, pos - r + u]
        uvs = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
        data = np.zeros((n, 6, FLOATS), np.float32)
        for k in range(6):
            data[:, k, 0:3] = corners[k]
            data[:, k, 3:7] = col
            data[:, k, 7:9] = uvs[k]
        return data.reshape(-1, FLOATS)

    def _draw_data(self, data):
        if data is None:
            return
        data = data[: MAX * 6]
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        # orphan the buffer first (it is filled several times per frame): no waiting for the GPU
        GL.glBufferData(GL.GL_ARRAY_BUFFER, MAX * 6 * FLOATS * 4, None, GL.GL_DYNAMIC_DRAW)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, data.nbytes, data)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(data))

    def draw(self, shader, glow_tex, smoke_tex, right, up, t, halos=()):
        """Call with the particle shader in use. Depth WRITES are turned off so
        see-through particles don't hide each other."""
        right, up = np.asarray(right, float), np.asarray(up, float)
        GL.glEnable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glActiveTexture(GL.GL_TEXTURE0)

        fade = np.clip(self.life / np.maximum(self.max_life, 1e-4), 0, 1)
        col = self.col.copy()
        col[:, 3] *= np.minimum(1.0, fade * 2.0)                  # fade out at the end of life
        smoke = ~self.additive
        # 1) smoke: normal alpha blending
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glBindTexture(GL.GL_TEXTURE_2D, smoke_tex)
        self._draw_data(self._build(self.pos[smoke], col[smoke], self.size[smoke], right, up))
        # 2) glowing things: additive blending (colours add up -> looks like light)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, glow_tex)
        add = self.additive
        pos, c, s = self.pos[add], col[add], self.size[add]
        ff = self.fireflies
        if ff is not None:
            blink = np.clip(np.sin(t * 2.2 * ff["speed"] + ff["phase"]) * 1.4 - 0.2, 0, 1)
            fc = np.column_stack([np.tile(ff["color"], (len(blink), 1)), blink])
            pos = np.vstack([pos, ff["pos"]])
            c = np.vstack([c, fc])
            s = np.concatenate([s, np.full(len(blink), 0.09)])
        if halos:                       # soft glow around lamps: light scattered by the fog
            hp = np.array([h[0] for h in halos], float)
            hs = np.array([h[1] for h in halos], float)
            hc = np.array([h[2] for h in halos], float)
            pos, c, s = np.vstack([pos, hp]), np.vstack([c, hc]), np.concatenate([s, hs])
        self._draw_data(self._build(pos, c, s, right, up))

        GL.glDepthMask(GL.GL_TRUE)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDisable(GL.GL_BLEND)
