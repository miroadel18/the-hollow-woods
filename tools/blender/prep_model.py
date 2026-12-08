"""tools/blender/prep_model.py - prepare a downloaded Sketchfab model for the game.

    blender -b --python tools/blender/prep_model.py -- SRC DST [options]

    --keep a,b        keep only objects whose name contains one of these words
    --drop a,b        delete objects whose name contains one of these words
    --cut x0,x1,y0,y1,z0,z1   delete every vertex inside this box (Blender coordinates,
                      Z up, before scaling); can be given several times
    --target N        reduce to about N triangles (Decimate modifier)
    --height H        scale the model so it is H metres tall
    --islands N       delete loose floating parts with fewer than N vertices (after welding)
    --origin base|top|centre   where (0,0,0) goes: the middle of the bottom, of the top,
                      or the centre of the bounding box

Textures and materials are kept.  The result is a glTF (separate .bin + textures)
that models.py can load with keep_origin=True."""
import bpy, sys, os
from mathutils import Vector, Matrix

args = sys.argv[sys.argv.index("--") + 1:]
src, dst = args[0], args[1]
opt = {"cut": []}
i = 2
while i < len(args):
    k, v = args[i].lstrip("-"), args[i + 1]
    if k == "cut":
        opt["cut"].append([float(x) for x in v.split(",")])
    else:
        opt[k] = v
    i += 2

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
keep = opt.get("keep", "").split(",") if opt.get("keep") else None
drop = opt.get("drop", "").split(",") if opt.get("drop") else []
for o in list(meshes):
    if (keep and not any(k in o.name for k in keep)) or any(d in o.name for d in drop):
        bpy.data.objects.remove(o, do_unlink=True)
        meshes.remove(o)
print("PREP kept", len(meshes), "objects")

# one object, transforms applied (world coordinates in the vertices)
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.active_object
for o in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
    bpy.data.objects.remove(o, do_unlink=True)

# cut boxes: select the vertices inside and delete them
if opt["cut"]:
    import bmesh
    bm = bmesh.new(); bm.from_mesh(obj.data)
    gone = [v for v in bm.verts if any(b[0] <= v.co.x <= b[1] and b[2] <= v.co.y <= b[3] and b[4] <= v.co.z <= b[5]
                                       for b in opt["cut"])]
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    bm.to_mesh(obj.data); bm.free()
    print("PREP cut", len(gone), "vertices")

tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
target = int(opt.get("target", 0))
if target and tris > target:
    # WELD first: scanned models come in many pieces (split at texture seams); reduced
    # separately, each piece shrinks on its own and cracks open between them
    vs0 = [v.co for v in obj.data.vertices]
    diag = (Vector((max(v.x for v in vs0), max(v.y for v in vs0), max(v.z for v in vs0))) -
            Vector((min(v.x for v in vs0), min(v.y for v in vs0), min(v.z for v in vs0)))).length
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=diag * 2e-4)
    bpy.ops.object.mode_set(mode="OBJECT")
    tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
if opt.get("islands"):
    # delete small FLOATING pieces (scan noise; e.g. the paper poppies hung in the Margam
    # staircase): every loose part with fewer than N vertices
    import bmesh
    bm = bmesh.new(); bm.from_mesh(obj.data); bm.verts.ensure_lookup_table()
    seen, gone, limit = set(), [], int(opt["islands"])
    for v0 in bm.verts:
        if v0.index in seen:
            continue
        part, stack = [], [v0]
        seen.add(v0.index)
        while stack:
            v = stack.pop(); part.append(v)
            for e in v.link_edges:
                o = e.other_vert(v)
                if o.index not in seen:
                    seen.add(o.index); stack.append(o)
        if len(part) < limit:
            gone += part
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    bm.to_mesh(obj.data); bm.free()
    print("PREP islands removed", len(gone), "vertices")
    tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
if target and tris > target:
    d = obj.modifiers.new("dec", "DECIMATE"); d.ratio = target / tris; d.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier="dec")

vs = [v.co for v in obj.data.vertices]
lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
s = float(opt["height"]) / (hi.z - lo.z) if "height" in opt else 1.0
where = opt.get("origin", "base")
c = (lo + hi) / 2
origin = Vector((c.x, c.y, lo.z if where == "base" else hi.z if where == "top" else c.z))
obj.data.transform(Matrix.Scale(s, 4) @ Matrix.Translation(-origin))
obj.data.update()
tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
# so a point P picked on the ORIGINAL model (Blender x, y, z) is in the game at
#   ((P.x - ox) * s,  (P.z - oz) * s,  -(P.y - oy) * s)        (glTF is Y-up)
print("PREP_OUT tris %d  scale %.5f  origin %.4f %.4f %.4f  size %.3f %.3f %.3f" % (
    tris, s, *origin, *((hi - lo) * s)))
# textures: the game shrinks them to 1024 px anyway (models.py), so store them at 1024
for img in bpy.data.images:
    if img.size[0] > 1024 or img.size[1] > 1024:
        f = 1024 / max(img.size)
        img.scale(max(1, int(img.size[0] * f)), max(1, int(img.size[1] * f)))
os.makedirs(dst, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=os.path.join(dst, "scene.gltf"), export_format="GLTF_SEPARATE",
                          export_apply=True, export_texture_dir="textures")
