"""tools/blender/bake_floors.py - where can you STAND inside a scanned room?

    blender -b --python tools/blender/bake_floors.py -- assets/k_stair assets/k_stair/floors.npz

Casts rays straight down through the model on a 0.25 m grid and keeps every surface
that faces up and has at least 1.8 m of free air above it: those are the floors,
stair treads, landings and galleries.  The game (keep.py) uses the table for the
wraith's height on the stair and to stop it at balustrades, pillars and walls.
Coordinates are the glTF model's own (Blender x, y), in metres."""
import bpy, sys, os
import numpy as np
from mathutils import Vector

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(src, "scene.gltf"))
sc = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
STEP, K, HEAD = 0.25, 6, 1.8
ext = float(sys.argv[sys.argv.index("--") + 3]) if len(sys.argv) > sys.argv.index("--") + 3 else 8.5
xs = np.arange(-ext, ext + 1e-6, STEP)
F = np.full((len(xs), len(xs), K), np.nan, np.float32)
W = np.zeros((len(xs), len(xs), K), np.uint8)       # walls next to each floor: 1 +x, 2 -x, 4 +y, 8 -y
DIRS = ((1, Vector((1, 0, 0))), (2, Vector((-1, 0, 0))), (4, Vector((0, 1, 0))), (8, Vector((0, -1, 0))))
for i, x in enumerate(xs):
    for j, y in enumerate(xs):
        hits, z = [], 30.0
        while True:
            ok, loc, n, *_ = sc.ray_cast(dg, Vector((x, y, z)), Vector((0, 0, -1)))
            if not ok:
                break
            hits.append((loc.z, n.z))
            z = loc.z - 0.02
        floors, above = [], 1e9            # walking DOWN the column: 'above' = the surface just over us
        for h, nz in hits:
            if nz > 0.55 and above - h >= HEAD:
                floors.append(h)
            above = h
        floors = sorted(floors)[:K]
        F[i, j, :len(floors)] = floors
        # THIN walls (one sheet, no top) are missed by the rays going down: look sideways too
        for k, f in enumerate(floors):
            m = 0
            for bit, d in DIRS:
                for up in (0.5, 1.0, 1.6):
                    ok, *_ = sc.ray_cast(dg, Vector((x, y, f + up)), d, distance=STEP * 0.55)
                    if ok:
                        m |= bit
                        break
            W[i, j, k] = m
np.savez_compressed(out, floors=F, walls=W, x0=xs[0], step=STEP)
print("BAKE", out, "columns with a floor:", int((~np.isnan(F[:, :, 0])).sum()), "of", len(xs) ** 2)
