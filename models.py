"""models.py - load 3D models made in other programs (glTF 2.0 files).

The models in assets/ were downloaded from Sketchfab (credits in CREDITS.md).
A glTF model is:
    scene.gltf   a JSON file: the NODES (a tree of transforms), MESHES,
                 MATERIALS and where every array of numbers is stored
    scene.bin    the raw numbers (vertex positions, normals, UVs, tangents, indices)
    textures/    images: base colour, NORMAL MAP, metallic/roughness

Loading = walking the node tree, multiplying the transforms down the tree
(like our own hierarchical characters), and baking them into the vertices.
Each material becomes one Mesh with 12 floats per vertex:
    position (3)  normal (3)  uv (2)  tangent (4)  -> the tangent is what
    normal mapping needs to turn the normal map's bumps into world space.

Textures are 2048 x 2048 in the download.  The first time a model is
loaded they are shrunk to 1024 x 1024 and saved in assets/<model>/.cache,
so later starts are fast (and use a quarter of the graphics memory).
"""
import json
import os
import struct

import glm
import numpy as np
from OpenGL import GL
from PIL import Image

import meshes as M
from glutils import HERE

ASSETS = os.path.join(HERE, "assets")
TEX_SIZE = 1024

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


class Material:
    def __init__(self, albedo, normal, tint):
        self.albedo = albedo        # texture: colour in rgb, GLOSS (1 - roughness) in alpha
        self.normal = normal        # texture or None
        self.tint = tint


class Model:
    """An imported model: one (Mesh, Material) per material, base at y = 0."""

    def __init__(self, name, parts, lo, hi):
        self.name, self.parts = name, parts
        self.lo, self.hi = lo, hi                 # bounding box after centring
        self.size = hi - lo

    @property
    def triangles(self):
        return sum(m.count for m, _ in self.parts) // 3


# ---------------------------------------------------------------------------
def _node_matrix(node):
    if "matrix" in node:
        return glm.mat4(*node["matrix"])          # glTF is column-major, like glm
    m = glm.mat4(1.0)
    if "translation" in node:
        m = glm.translate(m, glm.vec3(*node["translation"]))
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        m = m * glm.mat4_cast(glm.quat(w, x, y, z))
    if "scale" in node:
        m = glm.scale(m, glm.vec3(*node["scale"]))
    return m


def _safe_path(folder, uri):
    """Only files INSIDE the model's folder may be read."""
    path = os.path.realpath(os.path.join(folder, uri.replace("%20", " ")))
    if not path.startswith(os.path.realpath(folder) + os.sep):
        raise ValueError("model refers to a file outside its folder: " + uri)
    return path


def _is_helper(g, mesh_index):
    """Leftovers that are not meant to be seen, e.g. Blender's black "freestyle"
    outline copy, which would cover the real object."""
    mesh = g["meshes"][mesh_index]
    if "freestyle" in mesh.get("name", "").lower():
        return True
    for prim in mesh["primitives"]:
        mi = prim.get("material")
        if mi is None:
            return False
        pbr = g["materials"][mi].get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr or max(pbr.get("baseColorFactor", (1, 1, 1))[:3]) > 0.02:
            return False
    return True                                    # pure black, untextured


class _Reader:
    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "scene.gltf")) as f:
            self.g = json.load(f)
        self.buffers = []
        for b in self.g["buffers"]:
            with open(_safe_path(folder, b["uri"]), "rb") as f:
                self.buffers.append(f.read())

    def accessor(self, index):
        acc = self.g["accessors"][index]
        view = self.g["bufferViews"][acc["bufferView"]]
        data = self.buffers[view["buffer"]]
        n, comps = acc["count"], COMPONENTS[acc["type"]]
        dtype = np.dtype(DTYPES[acc["componentType"]])
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", 0) or comps * dtype.itemsize
        if stride == comps * dtype.itemsize:
            arr = np.frombuffer(data, dtype, n * comps, start).reshape(n, comps)
        else:                                       # interleaved data: pick every stride bytes
            raw = np.frombuffer(data, np.uint8, (n - 1) * stride + comps * dtype.itemsize, start)
            arr = np.lib.stride_tricks.as_strided(raw, (n, comps * dtype.itemsize), (stride, 1))
            arr = arr.copy().view(dtype).reshape(n, comps)
        arr = arr.astype(np.float32 if dtype.kind == "f" else np.uint32)
        if acc.get("normalized") and dtype.kind in "iu":
            arr = arr / float(np.iinfo(dtype).max)
        return arr


# ---------------------------------------------------------------------------
# textures (shrunk once, then cached as raw numpy arrays)
# ---------------------------------------------------------------------------
def _image(reader, tex_info, mode):
    if tex_info is None:
        return None
    tex = reader.g["textures"][tex_info["index"]]
    uri = reader.g["images"][tex["source"]]["uri"]
    path = _safe_path(reader.folder, uri)
    img = Image.open(path).convert(mode)
    if img.width > TEX_SIZE or img.height > TEX_SIZE:
        img = img.resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _cached(folder, key, make):
    cache = os.path.join(folder, ".cache")
    path = os.path.join(cache, key + ".npy")
    src = os.path.join(folder, "scene.gltf")
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(src):
        return np.load(path)
    arr = make()
    if arr is not None:
        os.makedirs(cache, exist_ok=True)
        np.save(path, arr)
    return arr


def _upload(arr):
    h, w, c = arr.shape
    fmt = GL.GL_RGBA if c == 4 else GL.GL_RGB
    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    for p, v in ((GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT), (GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT),
                 (GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, p, v)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, fmt, w, h, 0, fmt, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(arr))
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    return tex


def _material(reader, index, white):
    if index is None:
        return Material(white, None, (0.6, 0.6, 0.6))
    mat = reader.g["materials"][index]
    pbr = mat.get("pbrMetallicRoughness", {})
    tint = tuple(pbr.get("baseColorFactor", (1, 1, 1, 1))[:3])
    key = "m%d" % index

    def albedo():
        base = _image(reader, pbr.get("baseColorTexture"), "RGB")
        mr = _image(reader, pbr.get("metallicRoughnessTexture"), "RGB")
        if base is None:
            return None
        rough = mr[:, :, 1] if mr is not None else np.full(base.shape[:2], 200, np.uint8)
        if rough.shape != base.shape[:2]:
            rough = np.asarray(Image.fromarray(rough).resize(base.shape[1::-1]))
        return np.dstack([base, 255 - rough])       # alpha = gloss: shiny where it is smooth

    a = _cached(reader.folder, key + "_albedo", albedo)
    n = _cached(reader.folder, key + "_normal", lambda: _image(reader, mat.get("normalTexture"), "RGB"))
    return Material(_upload(a) if a is not None else white, _upload(n) if n is not None else None, tint)


# ---------------------------------------------------------------------------
def load(name, white_texture, split=False, keep_origin=False):
    """Load assets/<name>/scene.gltf.  The model is centred on x/z with its base at y = 0.
    split=True: a "pack" file with one object per material (e.g. three towers)
    becomes a list of separate Models, one per material."""
    folder = os.path.join(ASSETS, name)
    r = _Reader(folder)
    g = r.g
    per_material = {}

    def visit(node_index, parent):
        node = g["nodes"][node_index]
        world = parent * _node_matrix(node)
        if "mesh" in node and not _is_helper(g, node["mesh"]):
            m = np.array(world, dtype=np.float64)          # numpy view of glm = rows of the matrix
            normal_m = np.linalg.inv(m[:3, :3]).T
            flip = np.linalg.det(m[:3, :3]) < 0
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:                # triangles only
                    continue
                a = prim["attributes"]
                pos = r.accessor(a["POSITION"]).astype(np.float64)
                n = len(pos)
                nor = r.accessor(a["NORMAL"]) if "NORMAL" in a else np.tile([0, 1, 0], (n, 1))
                uv = r.accessor(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.zeros((n, 2))
                tan = r.accessor(a["TANGENT"]) if "TANGENT" in a else np.tile([1, 0, 0, 1], (n, 1))
                idx = r.accessor(prim["indices"]).ravel() if "indices" in prim else np.arange(n)
                # (numpy 2.0 on macOS prints false "divide by zero" warnings for matmul)
                with np.errstate(all="ignore"):
                    pos = np.hstack([pos, np.ones((n, 1))]) @ m.T
                    nor = nor @ normal_m.T
                    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-8)
                    t3 = tan[:, :3] @ m[:3, :3].T
                    t3 /= np.maximum(np.linalg.norm(t3, axis=1, keepdims=True), 1e-8)
                tw = tan[:, 3:4] * (-1.0 if flip else 1.0)
                tri = idx.reshape(-1, 3)
                if flip:                                    # mirrored node: keep the winding
                    tri = tri[:, ::-1]
                v = np.hstack([pos[:, :3], nor, uv, t3, tw]).astype(np.float32)
                if not np.isfinite(v).all():
                    raise ValueError(f"{name}: broken vertex data")
                per_material.setdefault(prim.get("material"), []).append((v, tri.ravel().astype(np.uint32)))
        for child in node.get("children", []):
            visit(child, world)

    scene = g["scenes"][g.get("scene", 0)]
    for root in scene["nodes"]:
        visit(root, glm.mat4(1.0))

    geos = {k: M.merge(v) for k, v in per_material.items()}
    groups = [[k] for k in geos] if split else [list(geos)]
    out = [_build(name, r, {k: geos[k] for k in grp}, white_texture, keep_origin) for grp in groups]
    return out if split else out[0]


def _build(name, r, geos, white_texture, keep_origin=False):
    """keep_origin=True: keep the model's own origin (e.g. a wing turning round its shoulder)."""
    allv = np.vstack([v for v, _ in geos.values()])
    lo, hi = allv[:, :3].min(axis=0), allv[:, :3].max(axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2], np.float32)
    if keep_origin:
        shift[:] = 0.0
    parts = []
    for k, (v, i) in geos.items():
        v = v.copy()
        v[:, :3] += shift
        parts.append((M.Mesh((v, i)), _material(r, k, white_texture)))
    lo, hi = lo + shift, hi + shift
    model = Model(name, parts, glm.vec3(*lo), glm.vec3(*hi))
    model.geometry = [(v[:, :8] + np.r_[shift, np.zeros(5, np.float32)], i) for v, i in geos.values()]
    return model


# ---------------------------------------------------------------------------
# every model is loaded ONCE and shared by all the places that use it
# ---------------------------------------------------------------------------
_loaded = {}


def get(name, white_texture, split=False, keep_origin=False):
    key = (name, split, keep_origin)
    if key not in _loaded:
        _loaded[key] = load(name, white_texture, split, keep_origin)
    return _loaded[key]


class Prop:
    """One placed copy of a Model in the world."""

    def __init__(self, model, matrix, scale, tint=(1, 1, 1), fog_scale=1.0, pos=None, yaw=0.0):
        self.model, self.matrix, self.tint = model, matrix, tint
        self.scale, self.pos, self.yaw = scale, pos, yaw          # kept so a prop can be turned later
        self.fog_scale = fog_scale                                # < 1: far scenery shows through the fog
        self.centre = glm.vec3(matrix * glm.vec4((model.lo + model.hi) * 0.5, 1.0))
        self.radius = glm.length(model.size) * 0.5 * scale      # bounding sphere
        self.cast_shadow = True                                   # False: far scenery (no lantern shadow)
