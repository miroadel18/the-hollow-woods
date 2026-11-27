"""tools/blender/castle.py - prepare a downloaded castle for the game:
     blender -b --python tools/blender/castle.py -- assets/castle assets/castle_game 150000
Imports the glTF, joins every part into ONE object, reduces it to the target number of
triangles (Decimate), gives it one material (the game paints it with its own stone
texture) and exports a light glTF the game can draw in a single draw call."""
import bpy, sys, os
src, dst, target = sys.argv[sys.argv.index("--") + 1:][:3]
target = int(target)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.join()
obj = bpy.context.active_object
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
print("CASTLE_IN", tris, "triangles", len(obj.data.materials), "materials", "size", tuple(round(d, 2) for d in obj.dimensions))
# merge vertices that touch (separate pieces share edges) so the decimation keeps the shape
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=0.0005)
bpy.ops.object.mode_set(mode="OBJECT")
ratio = min(1.0, target / max(tris, 1))
d = obj.modifiers.new("dec", "DECIMATE"); d.ratio = ratio; d.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier="dec")
obj.data.materials.clear()
mat = bpy.data.materials.new("castle_stone"); mat.use_nodes = True
obj.data.materials.append(mat)
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.cube_project(cube_size=6.0)                  # simple box mapping for the stone texture
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.shade_flat()
tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
print("CASTLE_OUT", tris, "triangles", "size", tuple(round(d, 2) for d in obj.dimensions))
os.makedirs(dst, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=os.path.join(dst, "scene.gltf"), export_format="GLTF_SEPARATE", export_apply=True)
