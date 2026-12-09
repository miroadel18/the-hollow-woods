"""tools/blender/fill_mountain.py - turn a ONE-SIDED photo-scanned rock face into a solid
mountain (Miro, 9 Dec: the ride's spires "look empty from inside, like a curtain").

    blender -b --python tools/blender/fill_mountain.py -- assets/mtn_peak assets/mtn_peak_full [--patch u0,v0,u1,v1]

The scan ('Peak, cliff, mountain, rock') is a leaning slab of rock, scanned from one side only.
  1. the scan is welded and lightly decimated (the FRONT face);
  2. a copy is turned round 180 degrees and moved so the two tops meet: now there is rock
     on the BACK as well, and together they make a ridge;
  3. what is left open (the two ends, gaps, the underside) is closed by a CORE: the convex
     hull of both faces, remeshed, made rough with noise and pulled just inside the scans,
     its UVs mapped into a small patch of plain rock in the scan's own texture."""
import bpy, bmesh, sys, os, math
from mathutils import Vector, Matrix

args = sys.argv[sys.argv.index("--") + 1:]
src, dst = args[0], args[1]
patch = (0.5, 0.1, 0.5005, 0.1005)                 # the plain rock fill at the bottom of the atlas
if "--patch" in args:
    patch = tuple(float(v) for v in args[args.index("--patch") + 1].split(","))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
front = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
bpy.context.view_layer.objects.active = front
for o in bpy.context.scene.objects:
    o.select_set(o == front)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mat = front.data.materials[0]

# 1. weld + decimate the scan
bm = bmesh.new(); bm.from_mesh(front.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.01)
bm.to_mesh(front.data); bm.free()
d = front.modifiers.new("dec", "DECIMATE"); d.ratio = 0.55; d.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier="dec")

vs = [v.co.copy() for v in front.data.vertices]
zmax = max(v.z for v in vs)
top = [v for v in vs if v.z > 0.9 * zmax]
ytop = sum(v.y for v in top) / len(top)
xtop = sum(v.x for v in top) / len(top)
print("top at", xtop, ytop, "zmax", zmax)

# 2. the back: a copy turned round, its top on the front's top
back = front.copy(); back.data = front.data.copy()
bpy.context.scene.collection.objects.link(back)
back.data.transform(Matrix.Translation((2 * xtop, 2 * ytop, 0)) @ Matrix.Rotation(math.pi, 4, "Z")
                    @ Matrix.Diagonal((1.0, 0.92, 0.94, 1.0)))

# 3. the core
pts = [v.co.copy() for v in front.data.vertices] + [v.co.copy() for v in back.data.vertices]
cmesh = bpy.data.meshes.new("core")
bm = bmesh.new()
for p in pts[::3]:
    bm.verts.new(p)
bmesh.ops.convex_hull(bm, input=bm.verts)
bm.to_mesh(cmesh); bm.free()
core = bpy.data.objects.new("core", cmesh)
bpy.context.scene.collection.objects.link(core)
cx = sum(p.x for p in pts) / len(pts); cy = sum(p.y for p in pts) / len(pts)
for v in cmesh.vertices:                                  # just inside the rock faces
    k = 0.88 - 0.2 * max(0.0, v.co.z) / zmax            # tapered: narrower towards the top, a PEAK
    v.co.x = cx + (v.co.x - cx) * k
    v.co.y = cy + (v.co.y - cy) * k
    v.co.z = max(0.0, v.co.z * 0.95)
for o in bpy.context.scene.objects:
    o.select_set(o == core)
bpy.context.view_layer.objects.active = core
r = core.modifiers.new("re", "REMESH"); r.mode = "VOXEL"; r.voxel_size = 1.6
bpy.ops.object.modifier_apply(modifier="re")
sm = core.modifiers.new("sm", "SMOOTH"); sm.factor = 1.0; sm.iterations = 8         # no voxel steps
bpy.ops.object.modifier_apply(modifier="sm")
tex = bpy.data.textures.new("rough", "CLOUDS"); tex.noise_scale = 3.5; tex.noise_depth = 4; tex.noise_type = "HARD_NOISE"
dp = core.modifiers.new("dp", "DISPLACE"); dp.texture = tex; dp.strength = 6.0; dp.mid_level = 0.75              # (mostly inwards)
bpy.ops.object.modifier_apply(modifier="dp")
core.data.materials.append(mat)
bpy.ops.object.shade_smooth()
# UVs: a box projection squeezed into a small patch of plain rock in the scan's texture
u0, v0, u1, v1 = patch
uv = core.data.uv_layers.new(name="UVMap")
for poly in core.data.polygons:
    n = poly.normal
    ax = max(range(3), key=lambda i: abs(n[i]))
    for li in poly.loop_indices:
        c = core.data.vertices[core.data.loops[li].vertex_index].co
        a, b = [(c.y, c.z), (c.x, c.z), (c.x, c.y)][ax]
        fa, fb = (a / 9.0) % 1.0, (b / 9.0) % 1.0
        fa, fb = 1 - abs(2 * fa - 1), 1 - abs(2 * fb - 1)           # mirrored: no seams
        uv.data[li].uv = (u0 + (u1 - u0) * fa, v0 + (v1 - v0) * fb)

# join and export
for o in bpy.context.scene.objects:
    o.select_set(o in (front, back, core))
bpy.context.view_layer.objects.active = front
bpy.ops.object.join()
print("tris", sum(len(p.vertices) - 2 for p in front.data.polygons))
os.makedirs(dst, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=os.path.join(dst, "scene.gltf"), export_format="GLTF_SEPARATE",
                          export_apply=True, export_texture_dir="textures", use_selection=True)
