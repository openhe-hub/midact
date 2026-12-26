# Copyright 2026 my-skydive-robo contributors.  Licensed under the Apache License, Version 2.0 (see LICENSE).
# Extends and adapts rua_harness/benches/libero/server.py and sim.py of Fast-RUA (https://github.com/roboterax/Fast-RUA),
# Copyright 2026 RobotEra Team, Apache License 2.0; changed as described below and in NOTICE.
"""Fast-RUA's LIBERO simulator server for full-duplex episodes (runs in the LIBERO environment).

    python sim_server.py FD      (started by episode.DuplexServer)

The scene, the controller and every operation are Fast-RUA's.  Added:
- an interruption: the episode side sets ``preempt`` in the shared block; the motion under way ends at
  the next 50 ms control step, and the arm brakes and holds where it is (real control steps, counted);
- pacing: a control step takes at least 1/RUA_DUPLEX_HZ s of wall clock (LIBERO's rate is 20 Hz);
- ``new_goal``: the instruction in force can change.  All libero_goal tasks share one scene, so the
  success predicates (LIBERO's own) are those of the suite's task that the words name, with a fresh
  step budget.  Success is reported once the goal holds with the gripper open (or for 3 s), which is
  stricter than LIBERO: a continuing session must not end with the object still in the hand;
- scripted disturbances (``disturb.json``, started by number through the shared block): "slide" moves an
  object over the table, "slip" takes the friction off the fingers and the held object for some steps;
- a recording: wall clock, qpos and gripper after every control step, and each predicate's changes.
"""
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]

import numpy as np  # noqa: E402

from rua_harness.benches import armserver  # noqa: E402
from rua_harness.benches.libero import server as libero_server, sim as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("duplex_shared", os.path.join(HERE, "shared.py"))
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)

# episode.DuplexServer sets both; without them the module can be imported but not run
REC = Path(os.environ["RUA_DUPLEX_REC"]) if "RUA_DUPLEX_REC" in os.environ else None
HZ = float(os.environ.get("RUA_DUPLEX_HZ", "20"))
CTL = shared.Shared(os.environ["RUA_DUPLEX_CTL"]) if "RUA_DUPLEX_CTL" in os.environ else None
BRAKE_STEPS = 10
RELEASED, HELD = 10, 60  # control steps the goal must hold: with the gripper told to open, or at all
OPEN = 0.9


def words(text):
    return set(re.findall(r"[a-z]+", text.lower())) - {"the", "a", "an", "now", "no", "please"}


class Goals:
    """LIBERO's success predicates of every task of the suite that this scene can be asked about."""

    def __init__(self, sim):
        self.rs = sim.rs
        root = type(sim.rs).__module__.split(".envs")[0]
        parse = importlib.import_module(root + ".envs.bddl_utils").robosuite_parse_problem
        self.goals = {}
        for path in sorted(Path(sim.bddl).parent.glob("*.bddl")):
            goal = parse(str(path))["goal_state"]
            try:
                for state in goal:
                    self.rs._eval_predicate(state)
            except Exception:  # noqa: BLE001 - names an object this scene does not have
                continue
            self.goals[path.stem] = goal

    def holds(self):
        return {k: bool(all(self.rs._eval_predicate(s) for s in g)) for k, g in self.goals.items()}

    def named(self, text):
        """The task whose name shares most words with ``text`` (Jaccard), or None below one half."""
        said = words(text)
        score = {k: len(said & words(k.replace("_", " "))) / max(1, len(said | words(k.replace("_", " "))))
                 for k in self.goals}
        best = max(score, key=score.get)
        return (best, round(score[best], 2)) if score[best] >= 0.5 else (None, round(score[best], 2))


class DuplexSim(S.LiberoSim):
    def reset(self, seed):
        facts = super().reset(seed)
        self.rs.horizon = 10 ** 9  # the budget is ours to keep, per instruction
        self.goals = Goals(self)
        self.goal = Path(self.bddl).stem
        self.truth = self.goals.holds()
        self.arm = None  # the controller, once Server.open has built it
        self.goal_run, self.free_run, self.preempted, self.braking, self.last = 0, 0, False, False, 0.0
        self.rows = {k: [] for k in ("t", "step", "qpos", "tcp", "opening")}
        self.events = open(REC / "sim_events.jsonl", "w", encoding="utf-8")
        self.log("scene", language=facts["instruction"], goal=self.goal, goals=sorted(self.goals.goals), truth=self.truth)
        path = REC / "disturb.json"
        self.scripted = json.loads(path.read_text()) if path.exists() else []
        self.push = None
        self.snap()
        return facts

    def log(self, kind, **kw):
        self.events.write(json.dumps({"t": time.monotonic(), "kind": kind, "step": self.steps, **kw}, default=str) + "\n")
        self.events.flush()

    def snap(self):
        t, r = time.monotonic(), self.rows
        tcp, opening = self.tcp()[:3, 3], self.finger_width() / 0.08
        moved = bool(r["tcp"]) and float(np.linalg.norm(tcp - r["tcp"][-1])) > 0.003
        if r["opening"] and opening < OPEN <= r["opening"][-1]:
            CTL["closings"] += 1
        holding = 0.02 < opening < OPEN and len(r["opening"]) > 4 and abs(opening - r["opening"][-4]) < 0.01
        CTL["moving_run"] = CTL["moving_run"] + 1 if moved else 0
        CTL["holding_run"] = (CTL["holding_run"] + (1 if moved else 0)) if holding else 0
        for k, v in (("t", t), ("step", self.steps), ("qpos", self.data.qpos.copy()), ("tcp", tcp), ("opening", opening)):
            r[k].append(v)
        CTL["opening"], CTL["x"], CTL["y"], CTL["z"] = opening, *tcp
        CTL["wx"], CTL["wy"] = self.data.site_xpos[self.site_id][:2]
        for b in shared.BODIES:
            try:
                xyz = self.data.xpos[self.model.body(b).id]
            except KeyError:
                continue
            for c, v in zip("xyz", xyz):
                CTL[f"{b}.{c}"] = v
        CTL["t_step"], CTL["steps"] = t, self.steps

    def disturb(self):
        """One control step of the disturbance under way (world frame; robot base at x = -0.66)."""
        if self.push is None:
            n = int(CTL["disturb"])
            if n <= CTL["disturbed"]:
                return
            self.push = dict(self.scripted[n - 1], number=n, n=0)
            self.log("disturb", **self.push)
        import mujoco

        p, m, d = self.push, self.model, self.data
        raw_m, raw_d = getattr(m, "_model", m), getattr(d, "_data", d)
        b = m.body(p["body"]).id
        j = int(m.body_jntadr[b])
        q, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        if p["what"] == "slide":
            ease = lambda x: x * x * (3 - 2 * x)  # noqa: E731
            part = ease((p["n"] + 1) / p["steps"]) - ease(p["n"] / p["steps"])
            d.qpos[q:q + 2] += np.array(p["dxy"]) * part
            d.qvel[v:v + 6] = 0.0
            mujoco.mj_forward(raw_m, raw_d)
        else:
            if p["n"] == 0:
                pads = [g for g in range(m.ngeom) if (m.body(m.geom_bodyid[g]).name or "").startswith("gripper0_")]
                p["friction"] = {g: m.geom_friction[g].copy() for g in pads + [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]}
                for g in p["friction"]:
                    m.geom_friction[g] = [1e-4, 1e-5, 1e-6]
                d.qvel[v + 2] = -0.4
            if p["n"] + 1 >= p["steps"]:
                for g, f in p["friction"].items():
                    m.geom_friction[g] = f
        p["n"] += 1
        if p["n"] >= p["steps"]:
            self.log("disturb_end", number=p["number"], body=p["body"], xyz=[round(float(x), 3) for x in d.xpos[b]])
            CTL["disturbed"] = p["number"]
            self.push = None

    def step(self, action):
        if self.over:
            return False
        if CTL["preempt"] and not self.braking:
            if not self.preempted:
                self.log("stop_seen")
            self.preempted = True
            return False
        wait = self.last + 1.0 / HZ - time.monotonic() if HZ > 0 else 0.0
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()
        self.disturb()
        t0 = time.perf_counter()
        self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        self.timings["physics_s"] += time.perf_counter() - t0
        truth = self.goals.holds()
        for name, value in truth.items():
            if value != self.truth[name]:
                self.log("predicate", goal=name, holds=value)
        self.truth = truth
        self.snap()
        self.goal_run = self.goal_run + 1 if self.goal and truth[self.goal] else 0
        self.free_run = self.free_run + 1 if self.goal_run and self.arm is not None and self.arm.grip_goal < 0 else 0
        if self.free_run >= RELEASED or self.goal_run >= HELD:
            self.success = True
            self.log("success", goal=self.goal)
        return not self.over

    def new_goal(self, text, budget):
        self.goal, score = self.goals.named(text)
        self.goal_run, self.free_run, self.success = 0, 0, False
        self.horizon = self.steps + int(budget)
        self.log("new_goal", text=text, goal=self.goal, score=score, horizon=self.horizon)
        return {"goal": self.goal, "score": score, "already": bool(self.goal and self.truth[self.goal])}

    def save(self):
        if getattr(self, "rows", None) and self.rows["t"]:
            np.savez_compressed(REC / "states.npz", **{k: np.array(v) for k, v in self.rows.items()})
            self.log("end", truth=self.truth, success=self.success)


class Server(libero_server.Server):
    def handle(self, op, args):
        if self.sim is not None:
            self.sim.preempted = False
        reply = super().handle(op, args)
        if op == "open":
            self.sim.arm = self.robot
        while self.sim is not None and self.sim.push is not None and not self.sim.over:
            self.robot.hold_step()  # a push does not freeze half-way because the arm has arrived
            if "proprio" in reply:
                reply["proprio"] = self.sim.proprio()
        if self.sim is not None and self.sim.preempted:
            self.brake()
            reply["preempted"] = True
            if "proprio" in reply:
                reply["proprio"] = self.sim.proprio()
        return reply

    def brake(self):
        """Stop the arm where it is: hold a point just ahead of the hand until it rests."""
        sim, robot = self.sim, self.robot
        sim.braking = True
        try:
            robot.integral[:] = 0.0
            _, hold = robot.site_now()
            hold = hold.copy()
            hold[:3, 3] += 0.08 * robot.velocity()[0]
            robot.hold = hold
            n = 0
            while n < BRAKE_STEPS and not sim.over and not robot.resting():
                n += robot.hold_step()[0]
            _, robot.hold = robot.site_now()
            sim.log("braked", steps=n)
        finally:
            sim.braking = False

    def op_new_goal(self, text, budget):
        return self.sim.new_goal(text, budget)

    def op_close(self):
        if self.sim is not None:
            self.sim.save()
        return super().op_close()


if __name__ == "__main__":
    S.LiberoSim = DuplexSim
    armserver.main(sys.argv[1:], Server())
