"""tools/blender/mountains.py - rough mountain shapes for the far scenery:
     blender -b --python tools/blender/mountains.py -- assets
Each mountain is a polar grid (rings x segments) whose height is a peak profile
plus RIDGED MULTIFRACTAL noise (sharp crests, deep gullies).  Unit size: radius 1,
height about 1 - the game scales and places them."""
import bpy, bmesh, sys, os, math, random
from mathutils import Vector, noise
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)

def mountain(name, seed, mesa=False, peaks=1):
    random.seed(seed)
    off = Vector((random.uniform(0, 100), random.uniform(0, 100), random.uniform(0, 100)))
    rings, segs = 28, 72
    me = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    extra = [(random.uniform(0.25, 0.6), random.uniform(0, 6.28), random.uniform(0.45, 0.8)) for _ in range(peaks - 1)]
    grid = []
    for i in range(rings + 1):
        r = i / rings
        row = []
        for j in range(segs):
            a = 2 * math.pi * j / segs
            x, y = math.cos(a) * r, math.sin(a) * r
            p = Vector((x * 2.2, y * 2.2, 0)) + off
            ridge = noise.ridged_multi_fractal(p, 1.0, 2.1, 5, 1.0, 2.0)
            if mesa:                                    # flat top (the castle stands on it), steep cliffs
                h = 1.0 if r < 0.55 else max(0.0, 1.0 - ((r - 0.55) / 0.45) ** 0.6)
                h = h * (0.92 + 0.06 * ridge) if r < 0.55 else h * (0.6 + 0.4 * ridge)
            else:
                h = max(0.0, 1.0 - r) ** 1.35
                for (er, ea, eh) in extra:              # secondary summits
                    d = math.hypot(x - math.cos(ea) * er, y - math.sin(ea) * er)
                    h = max(h, eh * max(0.0, 1.0 - d / 0.55) ** 1.4)
                h *= 0.65 + 0.45 * ridge
            if i == rings:
                h = -0.15                               # a skirt below the fog, so no gap shows
            jag = 1.0 + 0.12 * noise.noise(p * 1.7)     # ragged outline
            row.append(bm.verts.new((x * jag, y * jag, h)))
        grid.append(row)
    top = bm.verts.new((0, 0, grid[0][0].co.z))
    for j in range(segs):
        bm.faces.new((top, grid[1][j], grid[1][(j + 1) % segs]))
    for i in range(1, rings):
        for j in range(segs):
            a, b = grid[i][j], grid[i][(j + 1) % segs]
            c, d = grid[i + 1][(j + 1) % segs], grid[i + 1][j]
            bm.faces.new((a, d, c, b))
    for row in grid[:1]:
        for v in row:
            if v.is_valid and not v.link_faces:
                bm.verts.remove(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me); bm.free()
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    dec = obj.modifiers.new("dec", "DECIMATE"); dec.ratio = 0.45
    bpy.ops.object.modifier_apply(modifier="dec")
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=0.35); bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    mat = bpy.data.materials.new(name); obj.data.materials.append(mat)
    folder = os.path.join(out, name); os.makedirs(folder, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(folder, "scene.gltf"), export_format="GLTF_SEPARATE",
                              use_selection=True, export_apply=True)
    print("MOUNTAIN", name, len(obj.data.polygons), "faces")

mountain("mountain_a", 1, peaks=1)
mountain("mountain_b", 2, peaks=3)
mountain("mountain_c", 3, peaks=2)
mountain("mountain_mesa", 4, mesa=True)
