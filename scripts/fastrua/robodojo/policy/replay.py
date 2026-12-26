"""Offline rendering of a recorded RoboDojo episode in Isaac Sim (ours).  No model.

Runs in place of the evaluation loop when $PD_REPLAY names a run directory with voice/sim.npz: puts the
recorded joints and object poses back and renders them with an extra 1080p camera.
    PD_FPS, PD_AT ("t,t,..": stills only), PD_SUBFRAMES
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

W, H = (int(v) for v in os.environ.get("PD_SIZE", "1920x1080").split("x"))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def look_at(eye, target):
    """World quaternion (w,x,y,z), Isaac "world" camera axes: +X forward, +Z up."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    m = np.stack([f, left, np.cross(f, left)], 1)
    w = np.sqrt(max(0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-4:
        return np.array([w, (m[2, 1] - m[1, 2]) / 4 / w, (m[0, 2] - m[2, 0]) / 4 / w, (m[1, 0] - m[0, 1]) / 4 / w])
    x = np.sqrt(max(0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    return np.array([(m[2, 1] - m[1, 2]) / 4 / x, x, (m[0, 1] + m[1, 0]) / 4 / x, (m[0, 2] + m[2, 0]) / 4 / x])


# camera path: a quadratic Bezier curve, eased at both ends; one slow move, no cuts
EYE = np.array([[0.45, 0.62, 1.32], [-0.05, 0.75, 1.30], [-0.42, 0.42, 1.16]])
AIM = np.array([[0.0, -0.14, 0.88], [-0.06, -0.16, 0.92], [-0.17, -0.19, 0.92]])
if os.environ.get("PD_PATH"):
    EYE, AIM = (np.array(v, float) for v in json.loads(os.environ["PD_PATH"]))


def pose(u):
    u = smooth(u)
    w = np.array([(1 - u) ** 2, 2 * u * (1 - u), u * u])
    return w @ EYE, w @ AIM


def run(env):
    from isaacsim.sensors.camera import Camera

    from XPolicyLab.policy.RuaDuplex import sim_side

    src = Path(os.environ["PD_REPLAY"])
    d = np.load(src / "voice/sim.npz")
    out = src / "frames_rtx"
    out.mkdir(exist_ok=True)
    arts, objs = sim_side.articulations(env), sim_side.blocks(env)
    dev = arts[0].device
    import torch

    cam = Camera(prim_path="/World/pd_cam", resolution=(W, H), frequency=25)
    cam.initialize()
    cam.set_focal_length(2.4)
    cam.set_horizontal_aperture(3.6)
    cam.set_vertical_aperture(3.6 * H / W)
    cam.set_clipping_range(0.05, 100)
    ev = [json.loads(x) for x in open(src / "voice/timeline.jsonl")]
    start = next(e["t"] for e in ev if e["kind"] == "agent_start")  # frame times count from the first request
    end = [e["t"] for e in ev if e["kind"] in ("done", "end")][0] + 2.0 - start
    pixels = {}
    rm = env.robot_manager
    last_active = 0
    fps = float(os.environ.get("PD_FPS", 30))
    at = os.environ.get("PD_AT")
    times = [float(x) for x in at.split(",")] if at else list(np.arange(0, end, 1 / fps))
    vt = d["vt"] - start
    t0, worst = time.time(), 0.0
    for n, t in enumerate(times):
        f = out / f"u{t:08.2f}.jpg"
        i = int(np.clip(np.searchsorted(vt, t, side="right") - 1, 0, len(vt) - 1))
        j = min(i + 1, len(vt) - 1)
        # between two native actions 1/25 s apart: interpolate; while the policy thinks: hold
        k = float(np.clip((t - vt[j] + sim_side.DT) / sim_side.DT, 0, 1)) if j > i else 0.0
        # the arm that moves (again) next to this moment: its wrist camera is shown, its gripper is tracked
        move = [float(np.abs(d[f"q{a}"][j][:6] - d[f"q{a}"][max(i - 1, 0)][:6]).max()) for a in range(len(arts))]
        if max(move) > 0.004:
            last_active = int(np.argmax(move))
        eye, target = pose(t / end)
        tcp = sim_side.arr(rm.get_real_endpose(rm.robot_list[last_active], [0], is_relative=False)[0])[:3] if n else target
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        v = tcp - eye
        scale = W * 2.4 / 3.6 / max(1e-3, v @ fwd)
        pixels[f"{t:.2f}"] = [round(float(W / 2 + scale * (v @ right))), round(float(H / 2 - scale * (v @ np.cross(right, fwd))))]
        if f.exists():
            continue
        for a, art in enumerate(arts):
            q = d[f"q{a}"][i] * (1 - k) + d[f"q{a}"][j] * k
            q = torch.tensor(q[None], dtype=torch.float32, device=dev)
            art.write_joint_state_to_sim(q, torch.zeros_like(q))
            art.set_joint_position_target(q)
            art.write_data_to_sim()
        for name, o in objs.items():
            p = d[f"obj_{name}"]
            quat = p[i][3:] * (1 - k) + p[j][3:] * k * np.sign(np.dot(p[i][3:], p[j][3:]) or 1)
            o.set_linear_velocity(torch.zeros(3))
            o.set_angular_velocity(torch.zeros(3))
            o.set_world_pose(*(torch.tensor(v, dtype=torch.float32) for v in (p[i][:3] * (1 - k) + p[j][:3] * k, quat / np.linalg.norm(quat))))
        cam.set_world_pose(eye, look_at(eye, target), camera_axes="world")
        env.sim_step(render=False)  # one 4 ms step from rest: this is what publishes the poses to the renderer
        for _ in range(int(os.environ.get("PD_SUBFRAMES", 4)) if n else 30):
            env.render()
        err = max(float(np.linalg.norm(sim_side.arr(o.get_world_pose()[0]) - (d[f"obj_{m}"][i][:3] * (1 - k) + d[f"obj_{m}"][j][:3] * k))) for m, o in objs.items())
        worst = max(worst, err)
        img = cam.get_rgba()
        Image.fromarray(np.asarray(img)[:, :, :3].astype(np.uint8)).save(f, quality=95)
        view = env.obs_manager.get_obs([0])[0]["vision"][("cam_left_wrist", "cam_right_wrist")[last_active]]["color"]
        Image.fromarray(np.asarray(view)[:, :, :3].astype(np.uint8)).save(out / f"w_{f.name}", quality=92)
        if n % 50 == 0:
            print(f"[pd] replay {n}/{len(times)} {time.time() - t0:.0f} s", flush=True)
    if not at:
        (out / "frames.json").write_text(json.dumps({"fps": fps, "u": [float(t) for t in times], "size": [W, H], "gripper_px": pixels}))
    print(f"[pd] replay done, largest object offset from the recording {worst * 1000:.2f} mm", flush=True)
    env.success[0] = False
