"""tools/blender/wraith.py - the wraith's body pieces:
     blender -b --python tools/blender/wraith.py -- assets
  robe   - a long robe with vertical pleats (folds) and a ragged, torn hem
  hood   - a hood SHELL with a deep opening at the front and a point at the back
  sleeve - two pieces (upper, lower); the lower one flares into a wide bell
  hand   - a thin, bony hand with long curled fingers
Each piece keeps its own joint as the origin (the game turns it around that point).
Written in GAME coordinates (x right, y up, z forward) and converted to Blender's
(x, -z, y) - the glTF exporter turns them back."""
import bpy, bmesh, sys, os, math
from mathutils import Vector, noise
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
G = lambda x, y, z: (x, -z, y)                    # game -> Blender

def export(obj, name, smooth=True):
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    if smooth:
        bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=0.4); bpy.ops.object.mode_set(mode="OBJECT")
    obj.data.materials.append(bpy.data.materials.new(name))
    folder = os.path.join(out, "wraith_" + name); os.makedirs(folder, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(folder, "scene.gltf"), export_format="GLTF_SEPARATE",
                              use_selection=True, export_apply=True)
    print("WRAITH", name, len(obj.data.polygons), "faces")

def lathe(name, rows, segs, ring, ragged=0.0, close_top=False):
    """rows of rings: ring(t, angle) -> game (x, y, z); t from 0 (top) to 1 (bottom)."""
    me = bpy.data.meshes.new(name); obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    grid = [[bm.verts.new(G(*ring(i / rows, 2 * math.pi * j / segs, j))) for j in range(segs)] for i in range(rows + 1)]
    for i in range(rows):
        for j in range(segs):
            bm.faces.new((grid[i][j], grid[i][(j + 1) % segs], grid[i + 1][(j + 1) % segs], grid[i + 1][j]))
    if close_top:
        bm.faces.new(list(reversed(grid[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me); bm.free()
    return obj

# ---- robe: from the shoulders (y 1.56) down to a torn hem (y ~0.2) ------------------
def robe_ring(t, a, j):
    y = 1.56 - 1.36 * t
    r = 0.22 + 0.25 * t ** 0.9                                        # wider towards the bottom
    pleat = (0.012 + 0.03 * t) * math.sin(11 * a + 0.6 * math.sin(3 * a))   # vertical folds
    r += pleat
    if t >= 0.999:                                                    # the torn hem
        y -= 0.05 + 0.12 * abs(noise.noise(Vector((math.cos(a) * 3.0, math.sin(a) * 3.0, 0.5))))
        y -= 0.06 * (j % 3 == 0)
    return (math.sin(a) * r, y, math.cos(a) * r * 0.84)
export(lathe("robe", 24, 64, robe_ring), "robe")

# ---- hood: an elongated shell, open at the front, pointed at the back ----------------
me = bpy.data.meshes.new("hood"); hood = bpy.data.objects.new("hood", me)
bpy.context.scene.collection.objects.link(hood)
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=1.0)
for v in bm.verts:
    x, y, z = v.co.x, v.co.z, -v.co.y                                # Blender -> game (unit sphere)
    gx, gy, gz = x * 0.17, y * 0.22, z * 0.2
    back_top = max(0.0, y) * max(0.0, -z)                             # the cowl's peak: up and back
    gy += 0.16 * back_top ** 1.5
    gz -= 0.15 * back_top ** 1.2
    gx *= 1.0 - 0.45 * back_top                                       # ...and narrow, so it ends in a point
    if z > 0.3 and y > 0.2:                                           # the brim overhangs the face
        gz += 0.035 * (z - 0.3) * (y - 0.2) * 4
    if y < -0.4:                                                      # it flares onto the shoulders
        gx *= 1.0 + 0.5 * (-y - 0.4)
        gz *= 1.0 + 0.4 * (-y - 0.4)
    v.co = Vector(G(gx, gy + 0.04, gz - 0.02))
opening = [f for f in bm.faces if (f.calc_center_median() - Vector(G(0, 0.0, 0))).normalized().dot(Vector(G(0, -0.25, 1)).normalized()) > 0.62]
bmesh.ops.delete(bm, geom=opening, context="FACES")
bm.to_mesh(me); bm.free()
so = hood.modifiers.new("solid", "SOLIDIFY"); so.thickness = 0.022; so.offset = 1.0
export(hood, "hood")

# ---- sleeves: upper (shoulder -> elbow) and lower (elbow -> a wide torn bell) --------
export(lathe("sleeve_upper", 6, 20, lambda t, a, j: (math.sin(a) * (0.085 + 0.012 * t), -0.33 * t,
                                                         math.cos(a) * (0.085 + 0.012 * t))), "sleeve_upper")
def bell(t, a, j):
    r = 0.095 + 0.085 * t ** 2.2 + 0.01 * math.sin(7 * a) * t
    y = -0.4 * t
    if t >= 0.999:
        y -= 0.05 * abs(noise.noise(Vector((math.cos(a) * 4.0, math.sin(a) * 4.0, 2.5)))) + 0.04 * (j % 4 == 0)
    return (math.sin(a) * r, y, math.cos(a) * r)
export(lathe("sleeve_lower", 10, 24, bell), "sleeve_lower")

# ---- hand: a narrow palm and four long, thin, curled fingers + a thumb ----------------
parts = []
bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=1.0, location=G(0, -0.05, 0.0))
palm = bpy.context.active_object; palm.scale = (0.045, 0.02, 0.06)          # Blender axes: x, -z(game), y(game)
parts.append(palm)
for k, dx in enumerate((-0.03, -0.01, 0.01, 0.03)):
    p = Vector(G(dx, -0.1, 0.0))
    length = 0.06 - 0.008 * abs(k - 1.5)
    bend = 0.0
    for seg in range(3):                                                 # three bones per finger, curling forward
        bend += 0.45
        d = Vector(G(0, -math.cos(bend) * length, math.sin(bend) * length * 0.8))
        bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=0.009, radius2=0.006, depth=d.length, location=p + d / 2)
        c = bpy.context.active_object; c.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); parts.append(c)
        p = p + d
        length *= 0.8
p = Vector(G(0.04, -0.06, 0.02)); d = Vector(G(0.02, -0.05, 0.04))
bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=0.01, radius2=0.006, depth=d.length, location=p + d / 2)
c = bpy.context.active_object; c.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); parts.append(c)
bpy.ops.object.select_all(action="DESELECT")
for o in parts: o.select_set(True)
bpy.context.view_layer.objects.active = palm
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
bpy.ops.object.join()
export(bpy.context.active_object, "hand")
