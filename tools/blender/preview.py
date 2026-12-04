"""tools/blender/preview.py - look inside a downloaded model:
     blender -b --python tools/blender/preview.py -- assets/<name> out.png [front|side]
Prints every mesh object (triangles, size, centre) and renders a quick preview
(Workbench renderer, camera framed on the whole model)."""
import bpy, sys, os, math
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
src, out = args[0], args[1]
view = args[2] if len(args) > 2 else "front"
bpy.ops.wm.read_factory_settings(use_empty=True)
path = os.path.join(src, "scene.gltf") if os.path.isdir(src) else src
bpy.ops.import_scene.gltf(filepath=path)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
lo = Vector((1e9, 1e9, 1e9)); hi = -lo
total = 0
for o in meshes:
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    a = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    b = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    lo = Vector(map(min, lo, a)); hi = Vector(map(max, hi, b))
    tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
    total += tris
    c = (a + b) / 2
    print("OBJ %-40s tris %7d  size %5.2f %5.2f %5.2f  centre %6.2f %6.2f %6.2f  mats %s" % (
        o.name[:40], tris, *(b - a), *c, [m.name for m in o.data.materials if m][:3]))
print("TOTAL", total, "size", tuple(round(v, 2) for v in hi - lo), "min", tuple(round(v, 2) for v in lo))
centre = (lo + hi) / 2
r = max(hi - lo) * 1.3
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
bpy.context.scene.collection.objects.link(cam)
d = Vector((0, -1, 0.25)) if view == "front" else Vector((1, 0, 0.25))
cam.location = centre + d.normalized() * r * 1.4
cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 50
bpy.context.scene.camera = cam
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "TEXTURE"
sc.render.resolution_x, sc.render.resolution_y = 640, 640
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
