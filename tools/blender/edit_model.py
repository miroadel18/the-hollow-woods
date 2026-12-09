"""tools/blender/edit_model.py - small surgery on a prepared game model (assets/NAME).

    blender -b --python tools/blender/edit_model.py -- assets/NAME [operations]

    --hole x0,x1,y0,y1,z0,z1
        open a doorway: the faces crossing this box are cut along its sides (bisect), then
        every face inside it is deleted - also big flat walls that have no vertex inside.
    --extract MATERIAL,x0,x1,y0,y1,z0,z1,hx,hy,hz,DST
        move the faces of MATERIAL inside the box to a new model assets/DST whose (0,0,0) is
        the point (hx, hy, hz) - a door's hinge - and give them some thickness.
    --drop MATERIAL,x0,x1,y0,y1,z0,z1
        delete the faces of MATERIAL inside the box.
    (MATERIAL may name several: A|B)

All coordinates are Blender's (Z up), as tools/blender/prep_model.py writes them.  The
model is written back where it was (glTF, separate .bin + textures)."""
import bpy, bmesh, sys, os
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
src = os.path.abspath(args[0])
ops = []
i = 1
while i < len(args):
    ops.append((args[i].lstrip("-"), args[i + 1].split(",")))
    i += 2

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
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
mats = [m.name for m in obj.data.materials]


def inside(p, b, eps=1e-4):
    return (b[0] - eps <= p.x <= b[1] + eps and b[2] - eps <= p.y <= b[3] + eps
            and b[4] - eps <= p.z <= b[5] + eps)


def faces_in(bm, b, mat=None):
    return [f for f in bm.faces if (mat is None or mats[f.material_index] in mat.split("|"))
            and inside(f.calc_center_median(), b)]


def write(o, dst):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    os.makedirs(dst, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(dst, "scene.gltf"), export_format="GLTF_SEPARATE",
                              export_apply=True, export_texture_dir="textures", use_selection=True)


for op, v in ops:
    bm = bmesh.new(); bm.from_mesh(obj.data)
    if op == "hole":
        b = [float(x) for x in v]
        for axis, k in ((0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)):
            n = Vector((0, 0, 0)); n[axis] = 1.0
            co = Vector((0, 0, 0)); co[axis] = b[k]
            cross = [f for f in bm.faces
                     if min(q.co[axis] for q in f.verts) < b[k] < max(q.co[axis] for q in f.verts)
                     and all(min(q.co[a] for q in f.verts) <= b[2 * a + 1] and max(q.co[a] for q in f.verts) >= b[2 * a]
                             for a in range(3) if a != axis)]
            if cross:
                geom = list({e for f in cross for e in f.edges}) + cross + list({q for f in cross for q in f.verts})
                bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=n)
        gone = faces_in(bm, b)
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        print("EDIT hole", b, "deleted", len(gone), "faces")
    elif op in ("extract", "drop"):
        mat, b = v[0], [float(x) for x in v[1:7]]
        sel = faces_in(bm, b, mat)
        if op == "extract":
            hinge = Vector([float(x) for x in v[7:10]])
            part = bmesh.new()
            vmap = {}
            for f in sel:
                for q in f.verts:
                    if q not in vmap:
                        vmap[q] = part.verts.new(q.co - hinge)
            uv_src = bm.loops.layers.uv.active
            uv_dst = part.loops.layers.uv.new("UVMap") if uv_src else None
            for f in sel:
                try:
                    g = part.faces.new([vmap[q] for q in f.verts])
                except ValueError:
                    continue
                g.material_index = f.material_index
                if uv_src:
                    for la, lb in zip(f.loops, g.loops):
                        lb[uv_dst].uv = la[uv_src].uv
            me = bpy.data.meshes.new(v[10])
            part.to_mesh(me)
            for m in obj.data.materials:
                me.materials.append(m)
            po = bpy.data.objects.new(v[10], me)
            bpy.context.scene.collection.objects.link(po)
            span = [max(q.co[a] for q in vmap) - min(q.co[a] for q in vmap) for a in range(3)]
            if min(span) < 0.02:                              # a flat card: give it some thickness
                mod = po.modifiers.new("thick", "SOLIDIFY")
                mod.thickness, mod.offset = 0.06, 0.0
            write(po, os.path.join(os.path.dirname(src), v[10]))
            bpy.data.objects.remove(po, do_unlink=True)
            print("EDIT extracted", len(sel), "faces to", v[10])
        bmesh.ops.delete(bm, geom=sel, context="FACES")
        print("EDIT", op, mat, "removed", len(sel), "faces")
    bm.to_mesh(obj.data)
    bm.free()

write(obj, src)
print("EDIT wrote", src)
