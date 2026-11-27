"""cloth.py - a cape that really flows: a VERLET mass-spring cloth simulation.

The cloth is a grid of particles (rows x cols).  The top row is pinned to
anchor points on the shoulders; every other particle is free.

Each step:
  1. VERLET INTEGRATION - a particle's velocity is not stored, it is the
     difference between where it is and where it was:
         new = pos + (pos - prev) * damping + acceleration * dt^2
     acceleration = gravity + air drag towards the wind velocity.
  2. CONSTRAINTS ("springs") - pairs of particles must stay at their rest
     distance.  Each pair is pulled/pushed back half the error each.
     Structural (left-right, up-down), shear (diagonals) and bend (skip one)
     constraints.  Repeating this a few times makes the cloth stiff enough.
  3. COLLISIONS - particles are pushed out of the body (an ellipse around the
     body axis at each height) and kept above the ground.

Everything is done with numpy on whole arrays at once (no Python loop over
particles), so a cloth of a few hundred particles costs well under a millisecond.

The bottom of the cape is TATTERED: the lowest rows are cut into strips (no
left-right springs there, and each strip has its own random length).
"""
import numpy as np

import meshes as M


class Cloth:
    def __init__(self, cols, rows, length, width_top, flare, rng, tatter=0.35, stiffness=6, drag=1.6):
        self.cols, self.rows = cols, rows
        self.n = cols * rows
        self.length = length
        self.iterations = stiffness
        self.drag = drag                      # how strongly the air pulls the cloth (lower = heavier cloth)
        self.pos = None                       # (n, 3), set on the first update (from the anchors)
        self.prev = None
        seg = length / (rows - 1)
        idx = np.arange(self.n).reshape(rows, cols)
        tatter_row = int(rows * (1 - tatter))
        self.tatter_row = tatter_row
        # FEATHERED HEM: below tatter_row the cloth is cut into narrow strips (two columns
        # each).  Every strip has its own, very different length, and its last few rows
        # taper to a point (see geometry) - torn rags instead of square ends.
        self.col_len = np.full(cols, rows)
        for c in range(0, cols - 1, 2):
            n_rows = rows - int(rng.integers(0, 2))            # (almost) full length: it still reaches the ground
            self.col_len[c] = self.col_len[c + 1] = n_rows
        # the small tears at the hem start at slightly different heights (not one straight line)
        self.slit = np.full(cols, rows)
        for c in range(1, cols - 1, 2):
            self.slit[c] = int(np.clip(tatter_row + rng.integers(-1, 2), 2, rows - 1))

        def pairs(a, b, rest):
            return [a.ravel(), b.ravel(), np.full(a.size, rest, float)]

        groups = []
        # vertical springs, split even/odd rows so no particle is in two pairs of one group
        for start in (0, 1):
            a, b = idx[start:-1:2, :], idx[start + 1::2, :]
            m = min(len(a), len(b))
            groups.append(pairs(a[:m], b[:m], seg))
        # horizontal springs (rest length grows down the cape: it flares out): every pair of
        # neighbouring columns, except across a tear (below where that tear starts)
        row_w = np.linspace(width_top, width_top * flare, rows) / (cols - 1)
        for parity in (0, 1):
            ai, bi, rr = [], [], []
            for c in range(parity, cols - 1, 2):
                last = rows if c % 2 == 0 else self.slit[c]
                for r in range(last):
                    ai.append(idx[r, c]); bi.append(idx[r, c + 1]); rr.append(row_w[r] * (0.9 if r >= tatter_row else 1.0))
            groups.append([np.array(ai), np.array(bi), np.array(rr)])
        # shear (diagonal) springs above the tatters
        for start in (0, 1):
            a, b = idx[start:tatter_row - 1:2, :-1], idx[start + 1:tatter_row:2, 1:]
            m = min(len(a), len(b))
            rest = np.sqrt(seg ** 2 + row_w[start:tatter_row - 1:2][:m, None] ** 2)
            groups.append([a[:m].ravel(), b[:m].ravel(), np.broadcast_to(rest, a[:m].shape).ravel()])
        # bend springs (every second particle down a column) - keeps the cape from crumpling
        for start in (0, 1, 2, 3):
            a, b = idx[start:-2:4, :], idx[start + 2::4, :]
            m = min(len(a), len(b))
            groups.append(pairs(a[:m], b[:m], seg * 2))
        self.groups = [(np.asarray(i), np.asarray(j), np.asarray(r, float)) for i, j, r in groups]

        # triangles: skip quads below a strip's ragged end
        tris = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                if r + 1 >= min(self.col_len[c], self.col_len[c + 1]):
                    continue
                if c % 2 == 1 and r >= self.slit[c]:
                    continue                                   # a tear between two strips
                a, b = idx[r, c], idx[r, c + 1]
                d, e = idx[r + 1, c], idx[r + 1, c + 1]
                tris += [a, d, b, b, d, e]
        self.indices = np.array(tris, np.uint32)
        v, u = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols), indexing="ij")
        self.uv = np.column_stack([u.ravel() * 1.5, v.ravel() * 2.5]).astype(np.float32)
        self.mesh = None

    # ------------------------------------------------------------------
    def reset(self, anchors, back=None, ground=None):
        """Lay the cloth out at rest: straight down from the anchors, and where it
        would go into the ground it lies along the ground behind the body instead
        (a cloth that starts underground would be shot upwards by the collision)."""
        seg = self.length / (self.rows - 1)
        p = np.repeat(anchors[None, :, :], self.rows, axis=0).astype(float)
        p[:, :, 1] -= np.arange(self.rows)[:, None] * seg
        p = p.reshape(-1, 3)
        if ground is not None and back is not None:
            g = ground(p[:, 0], p[:, 2]) + 0.04
            under = np.maximum(g - p[:, 1], 0.0)            # how far below the ground
            p[:, 0] += back[0] * under
            p[:, 2] += back[2] * under
            p[:, 1] = np.maximum(p[:, 1], ground(p[:, 0], p[:, 2]) + 0.04)
        self.pos = p
        self.prev = self.pos.copy()
        self.last_anchor = anchors.mean(axis=0)

    def step(self, dt, anchors, wind, body_inv, body, ellipse, ground):
        """anchors: (cols, 3) world positions of the top row.
        body_inv / body: 4x4 numpy matrices world->body and body->world.
        ellipse(y_local) -> (rx, rz) radii of the body at that height.
        ground(x, z) -> ground height (numpy arrays)."""
        centre = anchors.mean(axis=0)
        back = centre - body[:3, 3]
        back[1] = 0.0
        back /= max(np.linalg.norm(back), 1e-6)
        if (self.pos is None or not np.isfinite(self.pos).all()
                or np.linalg.norm(centre - self.last_anchor) > 1.5):    # first frame, teleport or explosion
            self.reset(anchors, back, ground)
            return
        self.last_anchor = centre
        steps = max(1, int(np.ceil(dt / (1 / 90))))
        h = dt / steps
        for _ in range(steps):
            vel = (self.pos - self.prev) / h
            acc = np.array([0.0, -9.8, 0.0]) + (np.asarray(wind) - vel) * self.drag     # gravity + air drag
            new = self.pos + (self.pos - self.prev) * 0.985 + acc * h * h
            self.prev = self.pos
            self.pos = new
            top = slice(0, self.cols)
            for _ in range(self.iterations):
                self.pos[top] = anchors
                for i, j, rest in self.groups:
                    d = self.pos[j] - self.pos[i]
                    dist = np.linalg.norm(d, axis=1, keepdims=True)
                    corr = d * (0.5 * (1.0 - rest[:, None] / np.maximum(dist, 1e-6)))
                    self.pos[i] += corr
                    self.pos[j] -= corr
            self.pos[top] = anchors
            self._collide(body_inv, body, ellipse, ground)

    def _collide(self, body_inv, body, ellipse, ground):
        p = self.pos
        with np.errstate(all="ignore"):                  # numpy 2.0 on macOS: false matmul warnings
            local = np.hstack([p, np.ones((len(p), 1))]) @ body_inv.T
        rx, rz = ellipse(local[:, 1])
        solid = rx > 0                                   # radius 0 = no body at this height
        rx, rz = np.where(solid, rx, 1.0), np.where(solid, rz, 1.0)
        k = (local[:, 0] / rx) ** 2 + (local[:, 2] / rz) ** 2
        inside = (k < 1.0) & solid
        if inside.any():
            s = 1.0 / np.sqrt(np.maximum(k[inside], 1e-6))
            local[inside, 0] *= s
            local[inside, 2] *= s
            with np.errstate(all="ignore"):
                p[:] = (local @ body.T)[:, :3]
        g = ground(p[:, 0], p[:, 2]) + 0.03
        below = p[:, 1] < g
        p[below, 1] = g[below]
        # friction on the ground: the dragging hem slows down
        self.prev[below] = p[below] * 0.4 + self.prev[below] * 0.6

    # ------------------------------------------------------------------
    def geometry(self):
        """Vertices (position, normal, uv) for drawing.  Normals from the grid
        neighbours (cross product of the two directions along the surface)."""
        g = self.pos.reshape(self.rows, self.cols, 3).copy()
        # taper every strip's last rows towards its centre line: pointed, feathered ends
        for c in range(0, self.cols - 1, 2):
            end = int(self.col_len[c]) - 1
            for r in range(max(self.tatter_row - 1, end - 3), end + 1):
                t = ((r - (end - 4)) / 4.0) ** 1.2                 # thinner and thinner towards the tip
                mid = (g[r, c] + g[r, c + 1]) * 0.5
                g[r, c] += (mid - g[r, c]) * t * 0.95
                g[r, c + 1] += (mid - g[r, c + 1]) * t * 0.95
        du = np.gradient(g, axis=1)
        dv = np.gradient(g, axis=0)
        n = np.cross(dv, du).reshape(-1, 3)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        return np.hstack([g.reshape(-1, 3), n, self.uv]).astype(np.float32), self.indices

    def upload(self):
        v, i = self.geometry()
        if self.mesh is None:
            self.mesh = M.Mesh((v, i), dynamic=True)
        else:
            self.mesh.update_vertices(v)
        return self.mesh
