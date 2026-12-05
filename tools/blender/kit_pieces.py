"""tools/blender/kit_pieces.py - split the "Medieval Underground Dungeon" modular kit
into one glTF per piece type, ready to be snapped together on a grid in the game:

    blender -b --python tools/blender/kit_pieces.py -- "assets/medieval_underground_dungeon_-_modular_asset_kit" assets/kit

Each piece: transforms applied, scaled to metres (x SCALE), origin at the middle of its
bottom (so it stands on the floor), textures kept but shrunk to 1024 px."""
import bpy, sys, os
from mathutils import Vector, Matrix

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
SCALE = 100.0
PIECES = {           # game name: Blender object name
    "wall": "Brick_wall_BRICKWALLS_0",
    "wall_b": "Brick_wall5_BRICKWALLS_0",
    "corner": "Brick_wall_corner_BRICKWALLS_0",
    "doorway": "Brick_wall_doorway_BRICKWALLS_0",
    "floor": "Tile_floor_Tile_Floor_0",
    "dirt": "Dirt_ground_Sand_0",
    "bars": "Bars_Trim_Sheet_0",
    "door": "Door_Trim_Sheet_0",
    "torch": "Wall_Torch_TORCHCHEST_0",
    "chest": "Chest_Body_TORCHCHEST_0",
    "chest_lid": "Chest_Hood_TORCHCHEST_0",
}

for img in []:
    pass
for name, objname in PIECES.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
    keep = bpy.data.objects.get(objname)
    if keep is None:
        print("KIT missing", objname)
        continue
    for o in list(bpy.context.scene.objects):
        if o is not keep and o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    keep.select_set(True)
    bpy.context.view_layer.objects.active = keep
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(o, do_unlink=True)
    vs = [v.co for v in keep.data.vertices]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    c = (lo + hi) / 2
    keep.data.transform(Matrix.Scale(SCALE, 4) @ Matrix.Translation(-Vector((c.x, c.y, lo.z))))
    keep.data.update()
    size = (hi - lo) * SCALE
    print("KIT %-10s tris %6d  size x %.2f  y %.2f  z %.2f" % (name, sum(len(p.vertices) - 2 for p in keep.data.polygons), *size))
    for img in bpy.data.images:
        if img.size[0] > 1024:
            f = 1024 / max(img.size)
            img.scale(int(img.size[0] * f), int(img.size[1] * f))
    out = os.path.join(dst, name)
    os.makedirs(out, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, "scene.gltf"), export_format="GLTF_SEPARATE",
                              export_apply=True, export_texture_dir="textures")
