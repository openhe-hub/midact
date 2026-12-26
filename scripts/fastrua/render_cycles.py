"""Re-render a recording with Blender Cycles (bpy), from what export_scene.py wrote.
    python render_cycles.py SCENE.npz OUT_DIR [--at T ...] [--view front|pair|close|low] [--wrist] [--samples N]
After scripts/repro/render_cycles.py; the camera is closer.  Object and arm poses are the recorded ones; lights,
materials and cameras are ours.  A picture depends only on the state index u, so still moments reuse one file.
"""
import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

p = argparse.ArgumentParser()
p.add_argument("scene"); p.add_argument("out")
p.add_argument("--at", type=float, nargs="*"); p.add_argument("--samples", type=int, default=48)
p.add_argument("--fps", type=int, default=30); p.add_argument("--size", default="1920x1080")
p.add_argument("--wrist", action="store_true"); p.add_argument("--project-only", action="store_true"); p.add_argument("--view", default="front")
p.add_argument("--window", type=float, nargs="*", help="only these spans of video time: FROM TO FROM TO ...")
p.add_argument("--start", type=float, default=0.0, help="begin at this fraction of the pictures and wrap round; several processes share one folder, finished pictures are skipped")
a = p.parse_args()
Z = np.load(a.scene)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
T, POS, ROT = Z["t"], Z["pos"], Z["rot"]

# ---- video time -> state index -------------------------------------------------------------
def u_of(t: float) -> float:
    i = int(np.searchsorted(T, t, side="right")) - 1
    if i < 0:
        return 0.0
    if i >= len(T) - 1:
        return float(len(T) - 1)
    span = min(T[i + 1] - T[i], 0.06)
    return round(i + max(0.0, 1 - (T[i + 1] - t) / span), 2)


# ---- scene ---------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = "CYCLES"
pref = bpy.context.preferences.addons["cycles"].preferences
pref.compute_device_type = "OPTIX"; pref.get_devices()
for dev in pref.devices:
    dev.use = dev.type == "OPTIX"
S.cycles.device = "GPU"; S.cycles.samples = a.samples; S.cycles.use_denoising = True
S.cycles.denoiser = "OPTIX"; S.cycles.max_bounces = 6; S.cycles.use_adaptive_sampling = True
S.render.use_persistent_data = True
S.render.resolution_x, S.render.resolution_y = map(int, a.size.split("x"))
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"
S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 95

images = {}
def image(t):
    if t not in images:
        px = Z[f"tex_{t}"]; h, w, n = px.shape
        im = bpy.data.images.new(f"tex{t}", w, h)
        rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = px[::-1, :, :3] / 255.0
        im.pixels.foreach_set(rgba.ravel()); im.pack(); images[t] = im
    return images[t]


def look(name, mat):  # roughness, metallic, coat
    if "burner" in name and "plate" not in name: return .35, .6, 0
    if "burner_plate" in name: return .4, .7, 0
    if "wine_bottle" in name and "main" in mat: return .06, 0, 1
    if "bowl" in name: return .25, .2, .3
    if "plate_1" in name: return .15, 0, .6
    if "robot0" in name or "gripper" in name: return .32, 0, .25
    if "handle" in mat: return .3, .7, 0
    if "cabinet" in name: return .4, 0, .15
    if "table" in name: return .6, 0, 0
    return .5, 0, 0


def material(i):
    name, mat, t = str(Z["names"][i]), str(Z["mats"][i]), int(Z["tex"][i])
    m = bpy.data.materials.new(f"{name}|{mat}"); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    r, me, coat = look(name, mat)
    b.inputs["Roughness"].default_value = r; b.inputs["Metallic"].default_value = me
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .08
    b.inputs["Alpha"].default_value = 1 if Z["rgba"][i][3] > .2 else .12
    c = [float(x) ** 2.2 for x in Z["rgba"][i][:3]]
    if ("robot0" in name) and min(c) > .75: c = [.80, .81, .83]
    if "wine_bottle" in name and t < 0: c = [.004, .03, .012]
    if name.startswith("gripper") and "hand" in name: c = [.72, .73, .75]
    b.inputs["Base Color"].default_value = (*c, 1)
    if mat in ("walls_mat", "floorplane"):  # a darker, plainer room than LIBERO's
        b.inputs["Base Color"].default_value = (.045, .055, .075, 1) if mat == "walls_mat" else (.03, .033, .04, 1)
        b.inputs["Roughness"].default_value = .85 if mat == "walls_mat" else .35
    elif t >= 0:
        n = nt.nodes.new("ShaderNodeTexImage"); n.image = image(t)
        nt.links.new(n.outputs["Color"], b.inputs["Base Color"])
    return m


objs = []
for i, g in enumerate(Z["geoms"]):
    kind, size = int(Z["type"][i]), Z["size"][i]
    if kind == 7:
        v, f = Z[f"v_{g}"], Z[f"f_{g}"]
        me = bpy.data.meshes.new(f"m{g}"); me.from_pydata(v.tolist(), [], f.tolist())
        if f"uv_{g}" in Z:
            uv = Z[f"uv_{g}"].reshape(-1, 2).copy(); uv[:, 1] = 1 - uv[:, 1]
            if len(me.loops) == len(uv):
                me.uv_layers.new().data.foreach_set("uv", uv.astype(np.float32).ravel())
        if len(me.loops) == 3 * len(f):
            me.polygons.foreach_set("use_smooth", [True] * len(f))
            nn = Z[f"n_{g}"].reshape(-1, 3)
            me.normals_split_custom_set((nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)).tolist())
        o = bpy.data.objects.new(f"g{g}", me); S.collection.objects.link(o); scale = (1, 1, 1)
    elif kind == 5:
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1, depth=2); o = bpy.context.object; scale = (size[0], size[0], size[1])
    elif kind == 0:
        bpy.ops.mesh.primitive_plane_add(size=2); o = bpy.context.object; scale = (size[0], size[1], 1)
    else:
        bpy.ops.mesh.primitive_cube_add(size=2); o = bpy.context.object; scale = tuple(map(float, size))
        if "table" in str(Z["names"][i]):  # one texture picture over the whole top
            uvl = o.data.uv_layers.active.data
            for poly in o.data.polygons:
                for li in poly.loop_indices:
                    co = o.data.vertices[o.data.loops[li].vertex_index].co
                    uvl[li].uv = (co.y / 2 + .5, co.x / 2 + .5)
            md = o.modifiers.new("b", "BEVEL"); md.width = .004; md.segments = 3
    o.data.materials.clear(); o.data.materials.append(material(i))
    o["scale0"] = scale; objs.append(o)


def light(name, loc, at, size, power, color):
    l = bpy.data.lights.new(name, "AREA"); l.size = size; l.energy = power; l.color = color
    o = bpy.data.objects.new(name, l); S.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


light("key", (1.0, 1.5, 2.7), (-.05, 0, .95), 1.0, 62, (1.0, .92, .82))
light("fill", (1.4, -1.5, 2.2), (-.1, 0, 1.0), 1.6, 20, (.75, .86, 1.0))
light("rim", (-1.6, -.9, 2.7), (-.4, 0, 1.2), .8, 60, (.45, .68, 1.0))
light("wall", (-1.2, 1.6, .5), (-2.0, .6, 1.6), .8, 14, (.25, .5, 1.0))
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.35, .42, .55, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .10

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); S.collection.objects.link(cam); S.camera = cam
cam.data.sensor_width = 36; cam.data.clip_start = .01
wc = bpy.data.objects.new("wrist", bpy.data.cameras.new("wrist")); S.collection.objects.link(wc)
wc.data.sensor_fit = "VERTICAL"; wc.data.angle = math.radians(float(Z["wfov"])); wc.data.clip_start = .005

# ---- camera path: slow orbit, look-at follows the smoothed gripper a little ------------------
tcp = POS[:, [i for i, n in enumerate(Z["names"]) if "gripper0_right_right_gripper" in str(n)][0]]
k = np.exp(-.5 * (np.arange(-90, 91) / 32.0) ** 2); k /= k.sum()
sm = np.stack([np.convolve(np.pad(tcp[:, j], 90, mode="edge"), k, "valid") for j in range(3)], 1)


def camera_at(u):
    j = int(u); fr = u - j; j2 = min(j + 1, len(sm) - 1)
    g = sm[j] * (1 - fr) + sm[j2] * fr
    f = u / max(len(sm) - 1, 1)
    az = math.radians(24 - 30 * f + 4 * math.sin(f * 9))
    r = 1.08 - .06 * math.sin(f * math.pi)
    at = Vector((-.07 + .16 * (g[0] + .1), .02 + .30 * g[1], 1.05 + .18 * (g[2] - 1.2)))
    if a.view == "low":  # over the table's right side
        az, r = math.radians(38), 1.0
    if a.view == "close":  # follows the hand
        az, r = math.radians(20 + 6 * math.sin(f * 7)), .62
        at = Vector((float(g[0]) + .02, float(g[1]), max(float(g[2]) - .12, .96)))
    loc = at + Vector((math.cos(az) * r, math.sin(az) * r, {'low': .34, 'close': .30}.get(a.view, .52)))
    if a.view == "pair":  # half-screen portrait view, the same fixed-pace camera on both sides
        az = math.radians(6 + 5 * math.sin(f * 3)); r = 1.22
        at = Vector((-.10, -.05 + .10 * g[1], .96 + .10 * (g[2] - 1.2)))
        loc = at + Vector((math.cos(az) * r, math.sin(az) * r, .72))
    cam.location = loc; cam.rotation_euler = (at - loc).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = 43 if a.view == "pair" else 36


def quat(R):
    return Matrix(R.tolist()).to_quaternion()


def pose(u):
    j = int(u); fr = u - j; j2 = min(j + 1, len(T) - 1)
    for i, o in enumerate(objs):
        loc = POS[j, i] * (1 - fr) + POS[j2, i] * fr
        q = quat(ROT[j, i]) if fr < 1e-3 else quat(ROT[j, i]).slerp(quat(ROT[j2, i]), fr)
        o.matrix_world = Matrix.LocRotScale(Vector(loc.tolist()), q, Vector(o["scale0"]))
    q = quat(Z["wrot"][j]).slerp(quat(Z["wrot"][j2]), fr)
    wc.matrix_world = Matrix.LocRotScale(Vector((Z["wpos"][j] * (1 - fr) + Z["wpos"][j2] * fr).tolist()), q, None)
    camera_at(u)


W, H = S.render.resolution_x, S.render.resolution_y
def shoot(u, stem):
    todo = [("", cam, W, H)] + ([("w_", wc, 480, 360)] if a.wrist else [])
    todo = [x for x in todo if not (out / f"{x[0]}{stem}.jpg").exists()]
    if todo:
        pose(u)
    for pre, c, w_, h_ in todo:
        S.camera = c; S.render.resolution_x, S.render.resolution_y = w_, h_
        S.render.filepath = str(out / f"{pre}{stem}.jpg"); bpy.ops.render.render(write_still=True)


if a.at:
    for t in a.at:
        shoot(u_of(t), f"at_{t:g}")
else:
    frames = [u_of(n / a.fps) for n in range(int(T[-1] * a.fps) + 1)]
    uniq = sorted(set(frames)); px = {}
    from bpy_extras.object_utils import world_to_camera_view
    for u in uniq:  # where the gripper is on screen, so that captions can get out of its way
        j = int(u); camera_at(u); bpy.context.view_layer.update()
        q = world_to_camera_view(S, cam, Vector(tcp[j].tolist())); px[f"{u:.2f}"] = [round(q.x * W), round((1 - q.y) * H)]
    (out / "frames.json").write_text(json.dumps({"fps": a.fps, "u": frames, "gripper_px": px}))
    if a.project_only: raise SystemExit
    print(len(frames), "frames", len(uniq), "unique", flush=True)
    if a.window:
        uniq = sorted({u for n, u in enumerate(frames) if any(lo <= n / a.fps <= hi for lo, hi in zip(a.window[::2], a.window[1::2]))})
    k = int(a.start * len(uniq))
    for n, u in enumerate(uniq[k:] + uniq[:k]):
        shoot(u, f"u{u:08.2f}")
        if n % 100 == 0: print(n, flush=True)
