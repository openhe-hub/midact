"""Export a fastrua.play recording for Blender: meshes, textures and every recorded pose (no physics is run).
    python export_scene.py RUN_DIR OUT.npz      (in Fast-RUA's LIBERO environment; after scripts/repro/export_scene.py)
"""
import argparse
import mujoco
import numpy as np
import json
from rua_harness.benches.libero.sim import LiberoSim

p = argparse.ArgumentParser()
p.add_argument("rec"); p.add_argument("out")
a = p.parse_args()
ev = [json.loads(x) for x in open(f"{a.rec}/timeline.jsonl")]
arg = ev[0]["args"]
t0 = next(e["t"] for e in ev if e["kind"] == "agent_start")
s = LiberoSim(arg["task"]); s.reset(arg["seed"])
m = getattr(s.model, "_model", s.model)
d = mujoco.MjData(m)
O = mujoco.mjtObj
geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 1]
out = {"geoms": np.array(geoms), "type": m.geom_type[geoms], "size": m.geom_size[geoms]}
names, mats, texs, seen = [], [], [], set()
for g in geoms:
    names.append(f"{mujoco.mj_id2name(m, O.mjOBJ_BODY, m.geom_bodyid[g])}|{mujoco.mj_id2name(m, O.mjOBJ_GEOM, g)}")
    mt = m.geom_matid[g]
    mats.append(mujoco.mj_id2name(m, O.mjOBJ_MATERIAL, mt) if mt >= 0 else "")
    t = int(np.max(m.mat_texid[mt])) if mt >= 0 else -1
    texs.append(t)
    if t >= 0 and t not in seen:
        seen.add(t)
        h, w = int(m.tex_height[t]), int(m.tex_width[t])
        if m.tex_type[t] == 1:
            h = w  # cube map: one face is enough, all six are the same picture here
        n = int(m.tex_nchannel[t]); at = int(m.tex_adr[t])
        out[f"tex_{t}"] = m.tex_data[at : at + h * w * n].reshape(h, w, n)
    if m.geom_type[g] == 7:
        k = int(m.geom_dataid[g])
        va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
        out[f"v_{g}"] = m.mesh_vert[va : va + vn]
        out[f"f_{g}"] = m.mesh_face[fa : fa + fn]
        na = m.mesh_normaladr[k]
        out[f"n_{g}"] = m.mesh_normal[na : na + m.mesh_normalnum[k]][m.mesh_facenormal[fa : fa + fn]]
        ta = m.mesh_texcoordadr[k]
        if ta >= 0:
            out[f"uv_{g}"] = m.mesh_texcoord[ta : ta + m.mesh_texcoordnum[k]][m.mesh_facetexcoord[fa : fa + fn]]
out["rgba"] = np.array([m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g] for g in geoms])
out["names"], out["mats"], out["tex"] = np.array(names), np.array(mats), np.array(texs)
st = np.load(f"{a.rec}/states.npz")
wrist = mujoco.mj_name2id(m, O.mjOBJ_CAMERA, "robot0_eye_in_hand")
P, R, CP, CR = [], [], [], []
for q in st["qpos"]:
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d)
    P.append(d.geom_xpos[geoms].copy()); R.append(d.geom_xmat[geoms].reshape(-1, 3, 3).copy())
    CP.append(d.cam_xpos[wrist].copy()); CR.append(d.cam_xmat[wrist].reshape(3, 3).copy())
out.update(pos=np.array(P, np.float32), rot=np.array(R, np.float32), wpos=np.array(CP), wrot=np.array(CR), wfov=m.cam_fovy[wrist], t=st["t"] - t0, step=st["step"], tcp=st["tcp"])
np.savez(a.out, **out)
print(len(geoms), "geoms", len(P), "states")
