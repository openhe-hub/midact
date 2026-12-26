"""Simulator side of the spoken redirect in RoboDojo (ours; copied into XPolicyLab/policy/PyRUA_Lean).

Runs inside the Isaac Sim client, wrapped around `eval_one_episode`.  Records the state after every native
action, keeps the video clock, and decides when an utterance starts from the state of the scene.

Video clock: one native action = 1/25 s (the robot's control period), waiting for the policy = wall clock.
Camera rendering for the policy and slower-than-real-time physics are not counted; both are logged in "wall".
"""
import json
import os
import time
import wave
from pathlib import Path

import numpy as np

DIR = Path(os.environ["PD_VOICE_DIR"]) if os.environ.get("PD_VOICE_DIR") else None
DT = 1 / 25


def arr(x):
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=float).reshape(-1)


def articulations(env):
    seen = {}
    for art in env.robot_manager.robot_key:
        seen.setdefault(id(art), art)
    return list(seen.values())


def blocks(env):
    return {k.split("env0_rigid_")[1]: o for k, o in env.scene_manager.get_objects([0], object_type="rigid").items()}


class Recorder:
    def __init__(self, env):
        self.env, self.vt, self.rows, self.fired, self.last, self.quiet = env, 0.0, [], 0, None, 0.0
        self.cues = json.loads(Path(os.environ["PD_CUES"]).read_text() if os.environ.get("PD_CUES") else "[]")
        self.arts, self.objs = articulations(env), blocks(env)
        self.label = {n: str(getattr(o, "instance_config", {}).get("label", n)) for n, o in self.objs.items()}
        self.tick(False)
        self.z0 = {n: p[2] for n, p in self.rows[0]["obj"].items()} if self.rows else {}
        self.snap()
        self.z0 = {n: p[2] for n, p in self.rows[0]["obj"].items()}
        meta = {"joints": [list(a.joint_names) for a in self.arts], "labels": self.label, "step_lim": int(env.step_lim),
                "models": {n: [str(getattr(o, "model_name", "")), str(getattr(o, "model_id", ""))] for n, o in self.objs.items()}}
        (DIR / "sim_meta.json").write_text(json.dumps(meta))
        print("[pd] objects", meta["labels"], meta["models"], self.z0, flush=True)

    def step(self):
        return int(self.env.take_action_cnt[0])

    def tick(self, waiting):
        tmp = DIR / "clock.tmp"
        tmp.write_text(json.dumps({"vt": self.vt, "wall": time.time(), "waiting": waiting, "step": self.step()}))
        os.replace(tmp, DIR / "clock.json")

    def snap(self):
        self.rows.append({
            "vt": self.vt, "wall": time.time(), "step": self.step(),
            "q": [arr(a.data.joint_pos[0]) for a in self.arts],
            "obj": {n: np.concatenate([arr(v) for v in o.get_world_pose()]) for n, o in self.objs.items()},
        })

    def acted(self):
        self.vt += DT
        self.snap()
        self.tick(False)
        if self.fired < len(self.cues):
            cue = self.cues[self.fired]
            name, lift = cue["lift"]  # "any": whichever block leaves the table; "other": any but the previous cue's
            names = [n for n in self.objs if name == "any" or (name == "other" and n != self.last) or n == name]
            up = [n for n in names if self.rows[-1]["obj"][n][2] - self.z0[n] > lift]
            if up and self.vt >= self.quiet:
                self.last = up[0]
                cue["wav"] = cue.get("wav") or cue["clips"][up[0]]
                with wave.open(cue["wav"]) as wf:
                    dur = wf.getnframes() / wf.getframerate()
                ev = {"i": self.fired, "vt": self.vt, "dur": dur, "wav": cue["wav"], "step": self.step(), "block": self.last}
                self.quiet = self.vt + dur + 1
                tmp = DIR / "cue.tmp"
                tmp.write_text(json.dumps(ev))
                os.replace(tmp, DIR / f"cue_{self.fired}.json")
                self.fired += 1
                print("[pd] cue", ev, flush=True)

    def call(self, client, **kw):
        t = time.time()
        self.tick(True)
        res = client.call(**kw)
        self.vt += time.time() - t
        self.tick(False)
        return res

    def save(self, verdict):
        r = self.rows
        np.savez_compressed(
            DIR / "sim.npz", vt=[x["vt"] for x in r], wall=[x["wall"] for x in r], step=[x["step"] for x in r], end=self.vt,
            **{f"q{i}": np.array([x["q"][i] for x in r]) for i in range(len(self.arts))},
            **{f"obj_{n}": np.array([x["obj"][n] for x in r]) for n in self.objs},
        )
        (DIR / "verdict.json").write_text(json.dumps({**verdict, "end_vt": self.vt}, default=str))


class Client:
    """The model client, with the time of `get_action` on the video clock."""

    def __init__(self, client, rec):
        self.client, self.rec = client, rec

    def call(self, func_name=None, **kw):
        if func_name == "get_action":
            return self.rec.call(self.client, func_name=func_name, **kw)
        if func_name == "trial_end":
            self.rec.save(kw.get("obs") or {})
        return self.client.call(func_name=func_name, **kw)


def attach(env, client):
    """Install the recorder; returns the client to use."""
    if DIR is None:
        return client
    if os.environ.get("PD_STEP_LIM"):
        env.step_lim = int(os.environ["PD_STEP_LIM"])
    text = os.environ.get("PD_INSTRUCTION")
    if text:
        env.obs_manager.instruction = [text for _ in env.obs_manager.instruction]
    rec = Recorder(env)
    act = env.take_action

    def take_action(action):
        act(action)
        rec.acted()

    env.take_action = take_action
    return Client(client, rec)
