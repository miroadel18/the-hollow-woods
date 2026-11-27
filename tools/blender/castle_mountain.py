"""tools/blender/castle_mountain.py - the mountain behind the gate that carries the castle:
     blender -b --python tools/blender/castle_mountain.py -- assets
A polar grid: a flat PLATEAU in the middle (the castle stands there), then rocky slopes
shaped with RIDGED MULTIFRACTAL noise (crests and gullies), a few rock terraces, and a
skirt that goes under the ground.  Unit size: radius 1, height 1 (the game scales it)."""
import bpy, bmesh, sys, os, math
from mathutils import Vector, noise
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
rings, segs = 60, 160
PLATEAU = 0.38
me = bpy.data.meshes.new("castle_mountain"); obj = bpy.data.objects.new("castle_mountain", me)
bpy.context.scene.collection.objects.link(obj)
bm = bmesh.new()
off = Vector((13.1, 47.7, 3.3))
grid = []
for i in range(rings + 1):
    r = i / rings
    row = []
    for j in range(segs):
        a = 2 * math.pi * j / segs
        x, y = math.cos(a) * r, math.sin(a) * r
        p = Vector((x * 3.0, y * 3.0, 0)) + off
        ridge = noise.ridged_multi_fractal(p, 1.0, 2.0, 6, 1.0, 2.0)          # ~0..1.5, sharp crests
        detail = noise.fractal(p * 4.0, 0.8, 2.0, 4)
        if r <= PLATEAU:
            h = 1.0 + 0.004 * detail                                          # flat for the castle
        else:
            u = (r - PLATEAU) / (1 - PLATEAU)                                 # 0 at the rim .. 1 at the foot
            slope = (1 - u) ** 0.7                                            # steep rock faces
            slope = math.floor(slope * 5) / 5 * 0.25 + slope * 0.75           # a hint of rock terraces
            rim = 1.0 if u > 0.06 else 1.0 - (0.06 - u) * 0.6                 # a small lip at the edge
            h = slope * rim * (0.88 + 0.22 * ridge) + 0.04 * detail
        if i == rings:
            h = -0.12                                                         # skirt under the ground
        jag = 1.0 + (0.09 * noise.noise(p * 1.3) if r > PLATEAU else 0.0)
        row.append(bm.verts.new((x * jag, y * jag, h)))
    grid.append(row)
centre = bm.verts.new((0, 0, 1.0))
for j in range(segs):
    bm.faces.new((centre, grid[1][j], grid[1][(j + 1) % segs]))
for i in range(1, rings):
    for j in range(segs):
        bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][(j + 1) % segs], grid[i][(j + 1) % segs]))
for v in grid[0]:
    if not v.link_faces:
        bm.verts.remove(v)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bm.to_mesh(me); bm.free()
bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
dec = obj.modifiers.new("dec", "DECIMATE"); dec.ratio = 0.5
bpy.ops.object.modifier_apply(modifier="dec")
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.cube_project(cube_size=0.08); bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.shade_smooth()
obj.data.materials.append(bpy.data.materials.new("rock"))
folder = os.path.join(out, "castle_mountain"); os.makedirs(folder, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=os.path.join(folder, "scene.gltf"), export_format="GLTF_SEPARATE",
                          use_selection=True, export_apply=True)
print("CASTLE_MOUNTAIN", len(obj.data.polygons), "faces")
