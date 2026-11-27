"""tools/blender/dragon.py - run:  blender -b --python tools/blender/dragon.py -- assets

Builds the dragon in three pieces (body, inner wing, outer wing) and exports each as glTF.
Blender axes: forward = -Y, up = +Z  (glTF/game: forward = +Z, up = +Y)."""
import bpy, bmesh, sys, math
from mathutils import Vector
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
skin_col = (0.09, 0.085, 0.09, 1)

def finish(obj, decimate=None):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    if decimate:
        d = obj.modifiers.new("dec", "DECIMATE"); d.ratio = decimate
        bpy.ops.object.modifier_apply(modifier="dec")
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15); bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    mat = bpy.data.materials.new(obj.name); mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = skin_col
    bsdf.inputs["Roughness"].default_value = 0.8
    obj.data.materials.append(mat)
    obj.select_set(False)

def skin_object(name, chains):
    """chains: list of [(point, rx, ry), ...]; consecutive points are joined.  The first point of
    the first chain is the root; later chains must start on an existing point."""
    me = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new(); index = {}; radii = {}
    for chain in chains:
        prev = None
        for (p, rx, ry) in chain:
            key = tuple(round(c, 3) for c in p)
            if key not in index:
                index[key] = bm.verts.new(p); radii[key] = (rx, ry)
            v = index[key]
            if prev is not None and prev is not v:
                bm.edges.new((prev, v))
            prev = v
    bm.to_mesh(me); bm.free()
    obj.modifiers.new("skin", "SKIN")
    layer = me.skin_vertices[0].data
    keys = list(index.keys())
    for i, key in enumerate(keys):
        layer[i].radius = radii[key]
        layer[i].use_root = (i == 0)
    sub = obj.modifiers.new("sub", "SUBSURF"); sub.levels = 2
    return obj

# ---- body: spine from tail tip to snout, legs, small arms --------------------------
spine = [((0, 14, -0.6), .08, .08), ((0, 12, -0.2), .22, .2), ((0, 10, 0.1), .38, .34), ((0, 8, 0.3), .58, .5),
         ((0, 6, 0.4), .85, .72), ((0, 4, 0.5), 1.2, 1.0), ((0, 2, 0.6), 1.45, 1.25), ((0, 0, 0.75), 1.6, 1.4),
         ((0, -1.8, 1.0), 1.35, 1.25), ((0, -3.2, 1.6), .95, .9), ((0, -4.5, 2.3), .75, .72), ((0, -5.8, 2.9), .62, .6),
         ((0, -7.0, 3.2), .56, .55), ((0, -8.1, 3.2), .62, .56), ((0, -9.3, 3.0), .42, .38), ((0, -10.3, 2.85), .26, .22)]
chains = [spine]
for s in (-1, 1):
    chains.append([((0, 4, 0.5), 1.2, 1.0), ((s * 1.0, 4.4, -0.5), .5, .5), ((s * 1.05, 5.4, -1.3), .32, .32), ((s * 0.95, 6.6, -1.5), .18, .14)])
    chains.append([((0, 0, 0.75), 1.6, 1.4), ((s * 1.0, -0.6, -0.4), .34, .34), ((s * 1.0, -0.4, -1.3), .22, .22), ((s * 0.9, 0.2, -1.6), .12, .1)])
body = skin_object("dragon_body", chains)
finish(body, decimate=0.35)
# horns and back spikes (cones joined into the body)
extras = []
for s in (-1, 1):
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.22, depth=1.9, location=(s * 0.38, -7.5, 3.95))
    h = bpy.context.active_object; h.rotation_euler = (math.radians(-60), s * math.radians(-18), 0); extras.append(h)
for k in range(7):
    y = -1.5 + k * 1.6
    bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=0.28 - k * 0.025, depth=0.9 - k * 0.07, location=(0, y, 0.75 + (1.35 - k * 0.15)))
    c = bpy.context.active_object; c.rotation_euler = (math.radians(35), 0, 0); extras.append(c)
for e in extras:
    e.data.materials.append(body.data.materials[0])
bpy.ops.object.select_all(action="DESELECT")
for e in extras: e.select_set(True)
body.select_set(True); bpy.context.view_layer.objects.active = body
bpy.ops.object.join()

# ---- wings: flat membranes stretched between bones, given a little thickness ----------
def wing(name, outline, bones, droop):
    me = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, -droop * max(0.0, y) ** 1.2)) for x, y in outline]
    bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    bm.to_mesh(me); bm.free()
    so = obj.modifiers.new("solid", "SOLIDIFY"); so.thickness = 0.07
    finish(obj)
    parts = [obj]
    for (a, b, r) in bones:                                   # bones: thick at the root, thin at the tip
        a, b = Vector((a[0], a[1], -droop * max(0, a[1]) ** 1.2)), Vector((b[0], b[1], -droop * max(0, b[1]) ** 1.2))
        bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=r, radius2=r * 0.45, depth=(b - a).length,
                                        location=(a + b) / 2)
        c = bpy.context.active_object
        c.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        c.data.materials.append(obj.data.materials[0]); parts.append(c)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts: p.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    bpy.ops.object.shade_smooth()
    return obj

# inner wing: pivot = shoulder (origin), from the shoulder to the WRIST at (5.5, -0.4);
# the membrane runs back to the flank in a curved trailing edge.  Its root goes 1.2 m
# INTO the body so no gap can show.
wing("dragon_wing_in",
     [(-1.2, -0.3), (2.5, -1.0), (5.5, -0.4), (4.8, 1.6), (3.6, 3.0), (2.0, 4.3), (0.3, 5.3), (-1.2, 5.0)],
     [((-1.2, -0.3), (2.5, -1.0), 0.36), ((2.5, -1.0), (5.5, -0.4), 0.3)], droop=0.05)
# outer wing: pivot = wrist (origin); four finger bones fan out, the membrane is scalloped
# (curves inwards) between the finger tips - the classic dragon / bat wing shape
wing("dragon_wing_out",
     [(0.0, -0.2), (3.5, -1.4), (8.0, -1.6), (6.3, 0.1), (7.4, 1.6), (5.3, 2.0), (5.6, 3.7), (3.6, 3.1),
      (2.2, 4.5), (0.6, 3.2), (-0.7, 2.0)],
     [((0, 0), (8.0, -1.6), 0.24), ((0, 0), (7.4, 1.6), 0.17), ((0, 0), (5.6, 3.7), 0.15), ((0, 0), (2.2, 4.5), 0.13)],
     droop=0.06)

import os
for name in ("dragon_wing_in", "dragon_wing_out"):            # mirrored copies for the right side
    src = bpy.data.objects[name]
    o = src.copy(); o.data = src.data.copy(); o.name = name + "_r"
    bpy.context.scene.collection.objects.link(o)
    o.scale = (-1, 1, 1)
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals(); bpy.ops.object.mode_set(mode="OBJECT")
for name in ("dragon_body", "dragon_wing_in", "dragon_wing_out", "dragon_wing_in_r", "dragon_wing_out_r"):
    obj = bpy.data.objects[name]
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True)
    folder = os.path.join(out, name); os.makedirs(folder, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(folder, "scene.gltf"), export_format="GLTF_SEPARATE",
                              use_selection=True, export_apply=True)
    print("EXPORTED", name, len(obj.data.polygons), "faces")
