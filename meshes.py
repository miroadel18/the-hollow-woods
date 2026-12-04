"""meshes.py - building 3D shapes from triangles.

Every vertex has 8 floats, the same layout as the course's CUBE_VERTICES:
    position (3)   normal (3)   texture coordinate (2)
    location 0     location 1   location 2

A "geometry" is a pair (vertices, indices) of numpy arrays.  The functions
below create basic shapes (box, cylinder, cone, sphere, terrain grid) and
combine them.  Many small objects - e.g. 300 trees - are MERGED into one big
geometry so they can be drawn with one glDrawElements call instead of 300.
"""
import ctypes
import math

import glm
import numpy as np
from OpenGL import GL

FLOATS_PER_VERTEX = 8


class Mesh:
    """A geometry uploaded to the GPU: VAO + VBO + EBO."""

    def __init__(self, geometry, dynamic=False):
        vertices, indices = geometry
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        indices = np.ascontiguousarray(indices, dtype=np.uint32)
        self.count = len(indices)

        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        usage = GL.GL_DYNAMIC_DRAW if dynamic else GL.GL_STATIC_DRAW
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, usage)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)

        # 8 floats per vertex, or 12 for imported models: + a TANGENT (4) for normal mapping
        floats = vertices.shape[1]
        stride = floats * 4
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        GL.glEnableVertexAttribArray(2)
        if floats >= 12:
            GL.glVertexAttribPointer(3, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(8 * 4))
            GL.glEnableVertexAttribArray(3)
        GL.glBindVertexArray(0)

    def update_vertices(self, vertices):
        """New vertex data, same layout and count (e.g. the cloth every frame)."""
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        # ORPHANING: ask for a fresh buffer first.  Writing into the old one while the
        # GPU may still be drawing last frame's cape would make the CPU wait for the GPU
        # (a stall = a visible hitch).  The driver recycles the old buffer later.
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, None, GL.GL_DYNAMIC_DRAW)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, vertices.nbytes, vertices)

    def draw(self):
        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self.count, GL.GL_UNSIGNED_INT, None)

    def delete(self):
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteBuffers(2, [self.vbo, self.ebo])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pack(positions, normals, uvs):
    return np.hstack([positions, normals, uvs]).astype(np.float32)


def glm_to_numpy(m):
    """glm stores matrices column by column; numpy wants rows."""
    return np.array(m.to_list(), dtype=np.float32).T


def transform(geometry, matrix):
    """Return a copy of the geometry moved/rotated/scaled by a glm mat4."""
    vertices, indices = geometry
    m = glm_to_numpy(matrix)
    v = vertices.copy()
    pos = np.hstack([v[:, 0:3], np.ones((len(v), 1), np.float32)])
    with np.errstate(all="ignore"):                  # numpy 2.0 on macOS: false matmul warnings
        v[:, 0:3] = (pos @ m.T)[:, 0:3]
        # normals use the inverse-transpose of the 3x3 part (handles non-uniform scale)
        normal_matrix = np.linalg.inv(m[0:3, 0:3]).T
        n = v[:, 3:6] @ normal_matrix.T
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    v[:, 3:6] = n / np.maximum(lengths, 1e-8)
    return v, indices.copy()


def merge(geometries):
    """Join many geometries into one (indices are shifted for each part)."""
    all_v, all_i, offset = [], [], 0
    for v, i in geometries:
        all_v.append(v)
        all_i.append(i + offset)
        offset += len(v)
    if not all_v:
        return np.zeros((0, 8), np.float32), np.zeros(0, np.uint32)
    return np.vstack(all_v), np.concatenate(all_i).astype(np.uint32)


# ---------------------------------------------------------------------------
# basic shapes
# ---------------------------------------------------------------------------
def box(sx=1.0, sy=1.0, sz=1.0, uv_scale=1.0):
    """A box centred on the origin, sizes sx * sy * sz. 4 vertices per face so
    every face has its own flat normal."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [  # normal, then 4 corners counter-clockwise seen from outside
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (sx, sy)),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], (sx, sy)),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], (sz, sy)),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], (sz, sy)),
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (sx, sz)),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (sx, sz)),
    ]
    pos, nor, uv, idx = [], [], [], []
    for n, corners, (w, h) in faces:
        base = len(pos)
        u, v = w * uv_scale, h * uv_scale
        for c, t in zip(corners, [(0, 0), (u, 0), (u, v), (0, v)]):
            pos.append(c)
            nor.append(n)
            uv.append(t)
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return _pack(np.array(pos), np.array(nor), np.array(uv)), np.array(idx, np.uint32)


def cylinder(r_bottom=0.5, r_top=0.5, height=1.0, segments=16, caps=True, uv_repeat=(1.0, 1.0)):
    """A cylinder standing on y = 0. With r_top = 0 it becomes a cone."""
    pos, nor, uv, idx = [], [], [], []
    slope = (r_bottom - r_top) / height          # tilts the side normals for cones
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        c, s = math.cos(a), math.sin(a)
        n = np.array([c, slope, s])
        n /= np.linalg.norm(n)
        u = i / segments * uv_repeat[0]
        pos += [(r_bottom * c, 0, r_bottom * s), (r_top * c, height, r_top * s)]
        nor += [n, n]
        uv += [(u, 0), (u, uv_repeat[1])]
    for i in range(segments):
        b = 2 * i
        idx += [b, b + 1, b + 3, b, b + 3, b + 2]
    if caps:
        for y, r, ny in ((0, r_bottom, -1), (height, r_top, 1)):
            if r <= 0:
                continue
            centre = len(pos)
            pos.append((0, y, 0))
            nor.append((0, ny, 0))
            uv.append((0.5, 0.5))
            for i in range(segments + 1):
                a = 2 * math.pi * i / segments
                pos.append((r * math.cos(a), y, r * math.sin(a)))
                nor.append((0, ny, 0))
                uv.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
            for i in range(segments):
                if ny > 0:
                    idx += [centre, centre + 2 + i, centre + 1 + i]
                else:
                    idx += [centre, centre + 1 + i, centre + 2 + i]
    return _pack(np.array(pos), np.array(nor, dtype=float), np.array(uv)), np.array(idx, np.uint32)


def cone(radius=0.5, height=1.0, segments=16, uv_repeat=(1.0, 1.0)):
    return cylinder(radius, 0.0, height, segments, caps=True, uv_repeat=uv_repeat)


def sphere(radius=0.5, segments=16, rings=10, uv_repeat=(1.0, 1.0)):
    pos, nor, uv, idx = [], [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings                # 0 at the top, pi at the bottom
        for s in range(segments + 1):
            theta = 2 * math.pi * s / segments
            n = (math.sin(phi) * math.cos(theta), math.cos(phi), math.sin(phi) * math.sin(theta))
            pos.append([radius * x for x in n])
            nor.append(n)
            uv.append((s / segments * uv_repeat[0], (1 - r / rings) * uv_repeat[1]))
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return _pack(np.array(pos), np.array(nor), np.array(uv)), np.array(idx, np.uint32)


def quad(w=1.0, h=1.0):
    """A flat rectangle facing +z, centred on the origin."""
    pos = np.array([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)])
    nor = np.array([(0, 0, 1)] * 4)
    uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    return _pack(pos, nor, uv), np.array([0, 1, 2, 0, 2, 3], np.uint32)


def terrain_grid(size, cells, height_fn, uv_repeat):
    """A square grid of (cells x cells) squares, size x size units, centred on
    the origin.  height_fn(x, z) gives the ground height at each corner.
    Many small squares (instead of one big one) also make the lighting smooth."""
    n = cells + 1
    xs = np.linspace(-size / 2, size / 2, n)
    X, Z = np.meshgrid(xs, xs)
    Y = height_fn(X, Z)
    # normals from the height differences of the neighbours (central differences)
    step = size / cells
    dYdx = np.gradient(Y, step, axis=1)
    dYdz = np.gradient(Y, step, axis=0)
    N = np.dstack([-dYdx, np.ones_like(Y), -dYdz])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    U = (X + size / 2) / size * uv_repeat
    V = (Z + size / 2) / size * uv_repeat
    vertices = np.column_stack([X.ravel(), Y.ravel(), Z.ravel(),
                                N[..., 0].ravel(), N[..., 1].ravel(), N[..., 2].ravel(),
                                U.ravel(), V.ravel()]).astype(np.float32)
    i = np.arange(cells)
    a = (i[:, None] * n + i[None, :]).ravel()    # top-left corner of each cell
    b, c, d = a + 1, a + n, a + n + 1
    indices = np.column_stack([a, c, b, b, c, d]).ravel().astype(np.uint32)
    return vertices, indices


def capsule(radius, length, segments=12, rings=8):
    """A pill shape hanging DOWN from the origin: from y = 0 to y = -length.
    Used for arms and legs, so the joint is at the origin."""
    pos, nor, uv, idx = [], [], [], []
    half = rings // 2
    rows = []
    for r in range(rings + 2):                       # top cap rows, then bottom cap rows
        if r <= half:
            phi = math.pi / 2 * r / half             # 0 .. 90 degrees
            centre = -radius
        else:
            phi = math.pi / 2 + math.pi / 2 * (r - half - 1) / half
            centre = -(length - radius)
        rows.append((phi, centre))
    for k, (phi, centre) in enumerate(rows):
        for s in range(segments + 1):
            th = 2 * math.pi * s / segments
            n = (math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th))
            pos.append((n[0] * radius, centre + n[1] * radius, n[2] * radius))
            nor.append(n)
            uv.append((s / segments, 1 - k / (len(rows) - 1)))
    for r in range(len(rows) - 1):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return _pack(np.array(pos), np.array(nor), np.array(uv)), np.array(idx, np.uint32)


def card():
    """A flat rectangle from x = 0 to 1 and y = -0.5 to 0.5 (normal +z).
    Foliage is made of many of these with a see-through texture."""
    pos = np.array([(0, -0.5, 0), (1, -0.5, 0), (1, 0.5, 0), (0, 0.5, 0)], float)
    nor = np.array([(0, 0, 1)] * 4, float)
    uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    return _pack(pos, nor, uv), np.array([0, 1, 2, 0, 2, 3], np.uint32)


def upright_card(w, h):
    """A rectangle standing on y = 0 (for grass and bushes), texture v = 0 at the bottom."""
    pos = np.array([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, h, 0), (-w / 2, h, 0)], float)
    nor = np.array([(0, 1, 0)] * 4, float)           # normals point up: lit like the ground
    uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    return _pack(pos, nor, uv), np.array([0, 1, 2, 0, 2, 3], np.uint32)


def flat_poly(points):
    """A flat polygon in the x-z plane (a triangle fan), e.g. a dragon wing."""
    pts = np.array(points, float)
    n = len(pts)
    pos = np.column_stack([pts[:, 0], np.zeros(n), pts[:, 1]])
    nor = np.tile([0.0, 1.0, 0.0], (n, 1))
    uv = (pts - pts.min(0)) / np.maximum(pts.max(0) - pts.min(0), 1e-6)
    idx = []
    for i in range(1, n - 1):
        idx += [0, i, i + 1]
    return _pack(pos, nor, uv), np.array(idx, np.uint32)


def align_y(direction):
    """A rotation matrix that turns the +y axis to point along 'direction'."""
    d = glm.normalize(direction)
    up = glm.vec3(0, 1, 0)
    axis = glm.cross(up, d)
    s = glm.length(axis)
    c = glm.dot(up, d)
    if s < 1e-6:
        return glm.mat4(1.0) if c > 0 else glm.rotate(glm.mat4(1.0), math.pi, glm.vec3(1, 0, 0))
    return glm.rotate(glm.mat4(1.0), math.atan2(s, c), axis / s)


def segment(p0, p1, r0, r1, sides=6, uv_v=1.0):
    """A tapered cylinder from point p0 to point p1 (a branch piece)."""
    d = p1 - p0
    length = glm.length(d)
    m = glm.translate(glm.mat4(1.0), p0) * align_y(d)
    return transform(cylinder(r0, r1, length, sides, caps=False, uv_repeat=(1, uv_v * length)), m)
