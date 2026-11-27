"""tools/blender/ghosts.py - our two ghosts (original designs, inspired by the style
of models the user liked):
     blender -b --python tools/blender/ghosts.py -- assets

  ghost_lady   the white lady: a thin girl in a long torn dress that dissolves into
               ragged strands at the bottom, long hair hanging over her face, arms held
               out from the body.  Floats.
  ghost_reaper the hunter: a tall stooped figure in a heavy hooded robe with an empty
               black hood, the robe hanging in long torn strands, one arm reaching
               forward with long pale bony fingers.

Each ghost is split into a BODY and its ARMS (separate meshes with the shoulder as
origin), so the game can move the arms.  Written in game coordinates (x, y up, z
forward), converted to Blender's (x, -z, y)."""
import bpy, bmesh, sys, os, math, random
from mathutils import Vector, noise
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
G = lambda x, y, z: (x, -z, y)

def new_obj(name):
    me = bpy.data.meshes.new(name); o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o); return o, me

def export(o, name, smooth=True):
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    for m in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    if smooth:
        bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=0.5); bpy.ops.object.mode_set(mode="OBJECT")
    o.data.materials.append(bpy.data.materials.new(name))
    folder = os.path.join(out, name); os.makedirs(folder, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(folder, "scene.gltf"), export_format="GLTF_SEPARATE",
                              use_selection=True, export_apply=True)
    print("GHOST", name, len(o.data.polygons), "faces")

def join(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join(); return bpy.context.active_object

def strands_skirt(name, top_y, top_r, bot_r, length, n_strands, rng, depth=0.85, sway=0.0, thick=0.015):
    """A skirt/robe that is solid at the top and splits into many thin torn strands.
    Each strand: a narrow ribbon from the waist down, of random length, tapering to a point."""
    o, me = new_obj(name)
    bm = bmesh.new()
    rows = 14
    for k in range(n_strands):
        a0 = 2 * math.pi * k / n_strands
        a1 = 2 * math.pi * (k + 1) / n_strands
        L = length * rng.uniform(0.7, 1.0)
        prev = None
        for i in range(rows + 1):
            t = i / rows
            y = top_y - L * t
            r = top_r + (bot_r - top_r) * t ** 0.8
            solid = t < 0.35                                   # the top part is one closed garment
            shrink = 1.0 if solid else max(0.04, 1.0 - (t - 0.35) / 0.65) ** 1.3
            mid = (a0 + a1) / 2
            half = (a1 - a0) / 2 * (1.0 if solid else 0.85 * shrink)
            wav = sway * math.sin(t * 5 + k) * t
            pts = []
            for a in (mid - half, mid + half):
                rr = r + 0.02 * noise.noise(Vector((a * 3, t * 4, k)))
                pts.append(bm.verts.new(G(math.sin(a) * rr + wav, y, math.cos(a) * rr * depth)))
            if prev:
                bm.faces.new((prev[0], prev[1], pts[1], pts[0]))
            prev = pts
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me); bm.free()
    so = o.modifiers.new("solid", "SOLIDIFY"); so.thickness = thick
    return o

def capsule(p0, p1, r0, r1):
    p0, p1 = Vector(G(*p0)), Vector(G(*p1))
    d = p1 - p0
    bpy.ops.mesh.primitive_cone_add(vertices=10, radius1=r0, radius2=r1, depth=d.length, location=(p0 + p1) / 2)
    c = bpy.context.active_object; c.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return c

def sphere(p, s, seg=16):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=1.0, location=G(*p))
    o = bpy.context.active_object; o.scale = (s[0], s[2], s[1])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); return o

def hand(origin, fingers_len, curl, spread=0.16, thick=0.011):
    """Long bony fingers fanning from origin, pointing down (-y) and curling forward (+z)."""
    parts = [sphere(origin, (0.035, 0.05, 0.022), 10)]
    for k in range(5):
        x = origin[0] + (k - 2) * 0.017
        p = Vector((x, origin[1] - 0.04, origin[2]))
        L = fingers_len * (0.7 if k in (0, 4) else 1.0)
        ang = 0.0
        for seg in range(3):
            ang += curl
            d = Vector(((k - 2) * spread * 0.05, -math.cos(ang) * L / 3, math.sin(ang) * L / 3))
            parts.append(capsule(tuple(p), tuple(p + d), thick, thick * 0.7))
            p = p + d
    return parts

rng = random.Random(7)

# ================= THE WHITE LADY ===================================================
# body: torso (bodice) + head + hair + the dissolving dress.  Height ~1.75 m, origin at the feet.
torso = capsule((0, 0.95, 0), (0, 1.42, 0), 0.13, 0.11)
chest = sphere((0, 1.3, 0.0), (0.15, 0.12, 0.1))
neck = capsule((0, 1.42, 0), (0, 1.52, 0), 0.045, 0.04)
head = sphere((0, 1.62, 0.0), (0.095, 0.12, 0.105), 20)
dress = strands_skirt("lady_dress", 1.0, 0.15, 0.42, 1.05, 34, rng, depth=0.8, sway=0.05)
# long hair: many thin strands from the crown, down over the face and shoulders
hair = []
for k in range(46):
    a = rng.uniform(-math.pi, math.pi)
    if abs(a) < 0.55:
        a = math.copysign(0.55 + rng.uniform(0, 0.25), a or 1.0)  # part the hair: the pale face shows
    front = math.cos(a) > 0.3
    top = Vector((math.sin(a) * 0.08, 1.7, math.cos(a) * 0.08))
    L = rng.uniform(0.45, 0.75) if not front else rng.uniform(0.35, 0.5)
    p = top
    for seg in range(4):
        out_r = 0.11 + 0.02 * seg
        q = Vector((math.sin(a) * out_r + rng.uniform(-0.02, 0.02), p.y - L / 4, math.cos(a) * out_r * (1.15 if front else 1.0)))
        hair.append(capsule(tuple(p), tuple(q), 0.012, 0.008))
        p = q
lady = join([torso, chest, neck, head, dress] + hair)
export(lady, "ghost_lady_body")
# arm (left; the right one is mirrored in the game): shoulder origin, hanging, slightly out, sleeve torn
upper = capsule((0, 0, 0), (0, -0.3, 0), 0.04, 0.035)
fore = capsule((0, -0.3, 0), (0, -0.56, 0.05), 0.035, 0.025)
sleeve = strands_skirt("lady_sleeve", -0.18, 0.05, 0.09, 0.32, 10, rng, depth=1.0, thick=0.008)
arm = join([upper, fore, sleeve] + hand((0, -0.6, 0.06), 0.13, 0.25))
export(arm, "ghost_lady_arm")

# ================= THE REAPER (the hunter) ===========================================
# body: shoulders, a deep hood, and a heavy robe falling into long torn strands. Origin at the feet, 2.6 m.
shoulders = sphere((0, 2.05, 0), (0.33, 0.14, 0.22))
spine = capsule((0, 1.0, -0.02), (0, 2.0, -0.04), 0.2, 0.24)
robe = strands_skirt("reaper_robe", 2.05, 0.3, 0.62, 2.05, 40, rng, depth=0.8, sway=0.06, thick=0.02)
o, me = new_obj("hood")                                         # the hood shell: open at the front
bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=72, v_segments=44, radius=1.0)
for v in bm.verts:
    x, y, z = v.co.x, v.co.z, -v.co.y
    gx, gy, gz = x * 0.24, y * 0.3, z * 0.27
    back = max(0.0, y) * max(0.0, -z)
    gy += 0.12 * back; gz -= 0.12 * back
    if z > 0.35 and y > 0.1: gz += 0.08 * (z - 0.35) * (y - 0.1) * 3        # the cowl overhangs the face
    if y < -0.5: gx *= 1 + 0.6 * (-y - 0.5); gz *= 1 + 0.5 * (-y - 0.5)
    v.co = Vector(G(gx, gy + 2.28, gz + 0.06))
# cut the face opening with a clean, slightly tilted plane (a smooth oval edge)
bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=Vector(G(0, 2.24, 0.13)),
                       plane_no=Vector(G(0, -0.25, 1)).normalized(), clear_outer=True)
bm.to_mesh(me); bm.free()
so = o.modifiers.new("s", "SOLIDIFY"); so.thickness = 0.025
sub = o.modifiers.new("sub", "SUBSURF"); sub.levels = 1
void = sphere((0, 2.25, -0.03), (0.17, 0.22, 0.16), 24)        # the black inside (a separate dark mesh)
reaper = join([shoulders, spine, robe, o])
export(reaper, "ghost_reaper_body")
bpy.ops.object.select_all(action="DESELECT"); void.select_set(True); bpy.context.view_layer.objects.active = void
export(void, "ghost_reaper_void")
# arm: a wide torn sleeve and a long pale bony hand (shoulder origin)
sl_upper = capsule((0, 0, 0), (0, -0.45, 0.02), 0.09, 0.1)
sl = strands_skirt("reaper_sleeve", -0.3, 0.11, 0.2, 0.75, 16, rng, depth=1.0, sway=0.03, thick=0.012)
bone = capsule((0, -0.45, 0.02), (0, -0.85, 0.06), 0.03, 0.022)
arm = join([sl_upper, sl, bone])
export(arm, "ghost_reaper_arm")
h = join(hand((0, -0.9, 0.07), 0.28, 0.3, thick=0.013))
export(h, "ghost_reaper_hand")
