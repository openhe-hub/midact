"""Run one `pyrualean play` episode with timed voice cues, and log what is needed to render it.

The episode goes through the unmodified command line (`pyrualean.play.main`); cues are written to
its stdin exactly as an operator would type them (`/wav PATH`, `/next-wav PATH`).  Around it this
script only observes: wall-clock time and qpos after every native action, each Python statement as
it starts and ends, steering events, `finish` calls.

    python voice_demo.py --rec DIR --cues cues.json [--pace-hz 20] -- <pyrualean play arguments>

cues.json: a list, run in order; each cue waits for its "when", then "delay_s".
  {"wav": PATH, "mode": "wav" | "next-wav"}            say something (redirect / follow-up task)
  {"slide": BODY, "dxy": [x, y], "steps": N}           push an object over the table (metres, card frame)
  {"slip": BODY, "steps": N}                           make a held object frictionless, so it drops
  when: "closing", "held:N", "open:N" (N actions in a row holding something / moving empty), "step:N",
        "finish:N", "now"; add "near": [BODY, metres] to also ask for the gripper's xy distance to it,
        and "lift": [BODY, metres] for the body to have been raised that much.
  "closing", "held" and "open" count from the previous cue on.
An utterance "is spoken" from the moment its condition holds, and the file is submitted when the
utterance ends (what a microphone with an endpointer would do): the arm keeps moving meanwhile.
After a spoken STOP, an utterance classified CONTINUE_OK releases the gate (the repository has no
spoken resume; `SteeringChannel.clear_safety_stop` is its call for an operator to make).
--pace-hz makes the simulator take at least 1/HZ s per native action (LIBERO's control rate is 20 Hz),
so one second of arm motion lasts one second of wall clock.
"""
import argparse
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from goals import GoalBook  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--rec", type=Path, required=True)
    p.add_argument("--cues", type=Path, default=None)
    p.add_argument("--pace-hz", type=float, default=20.0)
    p.add_argument("--turn-based", default="", metavar="ASR_URL",
                   help="normal harness: the transcript reaches the model with the result of the cell that is running, "
                        "as benchmarks/rt_bench.py does for its turn-based baseline")
    a = p.parse_args(argv[:cut])
    play_args = argv[cut + 1 :]
    a.rec = a.rec.resolve()
    a.rec.mkdir(parents=True, exist_ok=True)
    cues = json.loads(a.cues.read_text()) if a.cues else []

    from pyrualean import arms, play
    from pyrualean.hosts import libero_scene
    from pyrualean.skydive import hooks, reflex, voice

    t0 = time.perf_counter()
    lock = threading.Lock()
    log_fh = open(a.rec / "timeline.jsonl", "w", encoding="utf-8")

    def log(kind: str, **kw) -> None:
        with lock:
            log_fh.write(json.dumps({"t": round(time.perf_counter() - t0, 4), "kind": kind, **kw}, ensure_ascii=False, default=str) + "\n")
            log_fh.flush()

    log("meta", argv=play_args, cues=cues, pace_hz=a.pace_hz)
    st = {"steps": 0, "closing": False, "held_n": 0, "open_n": 0, "push": None, "finishes": 0, "held": False, "lifted": False, "zc": None, "z0": {}, "scene": None}
    times, steps, qpos, tcps, openings = [], [], [], [], []

    # -- the simulator --------------------------------------------------------------------------
    Scene = libero_scene.LiberoScene
    init, act = Scene.__init__, Scene.act

    def snap(scene) -> None:
        times.append(time.perf_counter() - t0)
        steps.append(int(scene.steps))
        qpos.append(scene.data.qpos.copy())
        tcps.append(scene.tcp_pose()[:3, 3].copy())
        openings.append(float(scene.opening()))

    def new_init(self, *args, **kw):
        init(self, *args, **kw)
        st["scene"] = self
        st["goals"] = GoalBook(self)
        st["truth"] = st["goals"].evaluate()
        log("scene", language=self.task_language, limit=self.limit, truth=st["truth"])
        snap(self)

    def joint_of(scene, body):
        m = scene.model
        b = scene.mujoco.mj_name2id(m, scene.mujoco.mjtObj.mjOBJ_BODY, body)
        j = int(m.body_jntadr[b])
        return b, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

    def disturb(scene) -> None:
        """One control step's worth of the running disturbance, on the simulation thread."""
        push = st["push"]
        if push is None:
            return
        m, d = scene.model, scene.data
        n = push.setdefault("n", 0)
        if n == 0:
            log("disturb", what=push["what"], body=push["body"], step=st["steps"], note=push.get("note", ""))
        b, q, v = joint_of(scene, push["body"])
        if push["what"] == "slide":
            total = push["steps"]
            ease = lambda x: x * x * (3 - 2 * x)  # noqa: E731
            part = ease((n + 1) / total) - ease(n / total)
            d.qpos[q : q + 3] += scene.frame.rot.T @ np.array([*push["dxy"], 0.0]) * part
            d.qvel[v : v + 6] = 0.0
            scene.mujoco.mj_forward(m, d)
            done = n + 1 >= total
        else:
            pads = [g for g in range(m.ngeom) if (scene.mujoco.mj_id2name(m, scene.mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith("gripper0_")]
            own = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            if n == 0:
                push["friction"] = {g: m.geom_friction[g].copy() for g in pads + own}
                for g in pads + own:
                    m.geom_friction[g] = [1e-4, 1e-5, 1e-6]
                d.qvel[v + 2] = -0.4
            done = n + 1 >= push["steps"]
            if done:
                for g, f in push["friction"].items():
                    m.geom_friction[g] = f
        push["n"] = n + 1
        if done:
            log("disturb_end", body=push["body"], step=st["steps"], xyz=[round(float(x), 3) for x in scene.frame.point(d.xpos[b])])
            st["push"] = None

    last = [0.0]

    def new_act(self, action, posture=None):
        wait = last[0] + 1.0 / a.pace_hz - time.perf_counter() if a.pace_hz > 0 else 0
        if wait > 0:
            time.sleep(wait)
        last[0] = time.perf_counter()
        disturb(self)
        ok = act(self, action, posture=posture)
        if ok:
            snap(self)
            st["steps"] = int(self.steps)
            if len(openings) > 1 and openings[-1] < 0.9 <= openings[-2]:
                st["closing"] = True
            moved = float(np.linalg.norm(tcps[-1] - tcps[-2])) > 0.003
            held = 0.01 < openings[-1] < 0.9 and len(openings) > 4 and abs(openings[-1] - openings[-4]) < 0.01
            if held and not st["held"]:
                st["zc"] = tcps[-1][2]
            st["held"] = held
            st["held_n"] = st["held_n"] + 1 if held and moved else (st["held_n"] if held else 0)
            st["open_n"] = st["open_n"] + 1 if openings[-1] > 0.9 and moved else 0
            st["lifted"] = bool(held and st["zc"] is not None and tcps[-1][2] > st["zc"] + 0.04)
            truth = st["goals"].evaluate()
            for name, val in truth.items():
                if val != st["truth"].get(name):
                    log("predicate", goal=name, holds=val, step=st["steps"])
            st["truth"] = truth
        return ok

    Scene.__init__, Scene.act = new_init, new_act

    # -- the agent ------------------------------------------------------------------------------
    pending: list[str] = []
    run_stmt = hooks.StreamingCellSession.execute_statement

    def new_stmt(self, code):
        log("stmt", cell=self.cell_index, code=code)
        ok = run_stmt(self, code)
        log("stmt_end", cell=self.cell_index, ok=bool(ok), preempted=self.preempted_event is not None)
        return ok

    hooks.StreamingCellSession.execute_statement = new_stmt
    tool = arms.ArmToolkit.execute_tool

    def new_tool(self, name, arguments):
        if name == "python":
            log("cell", code=arguments.get("code"), step=st["steps"])
        res = tool(self, name, arguments)
        if name == "python":
            log("cell_end", step=st["steps"], error="exception" in res.result or "error" in res.result)
            if a.turn_based and pending:
                res.result["steering_update"] = [f"[user_steer] {x}" for x in pending]
                pending.clear()
                if "cam_head.png" not in (res.result.get("images") or []):  # a fresh look, as in rt_bench.py
                    res.images.append(self.robo.artifact("cam_head.png"))
                    res.result.setdefault("images", []).append("cam_head.png")
                log("deliver", text=res.result["steering_update"], step=st["steps"])
        elif a.turn_based and pending:
            log("undelivered", text=list(pending))
        if name == "finish":
            st["finishes"] += 1
            log("finish", arguments=arguments, n=st["finishes"], step=st["steps"], truth=st["truth"])
        return res

    arms.ArmToolkit.execute_tool = new_tool
    push, resolve = reflex.SteeringChannel.push_steering, reflex.SteeringChannel.resolve_pending_transcript

    def new_push(self, text, **data):
        ev = push(self, text, **data)
        log("steer", text=text, data=data, step=st["steps"])
        return ev

    def new_resolve(self, text=None, **kw):
        resolve(self, text, **kw)
        log("transcript", text=text, step=st["steps"])

    reflex.SteeringChannel.push_steering = new_push
    reflex.SteeringChannel.resolve_pending_transcript = new_resolve
    pop = voice.VoiceDuplexStream.pop_next_task

    def new_pop(self, timeout_s=0.0):
        task = pop(self, timeout_s)
        if task:
            log("next_task", text=task, step=st["steps"])
        return task

    voice.VoiceDuplexStream.pop_next_task = new_pop
    classify, submit = voice.FastSys1Client.classify, voice.VoiceDuplexStream.submit_wav

    def new_classify(self, wav_path, **kw):
        res = classify(self, wav_path, **kw)
        log("intent", intent=res.intent, text=res.raw.get("transcript"), ms=res.latency_ms, error=res.raw.get("classify_error"), step=st["steps"])
        return res

    def new_submit(self, wav_path, **kw):
        ev = submit(self, wav_path, **kw)
        gate = self.steering.gate
        if ev.intent == "CONTINUE_OK" and gate is not None and gate.hazard_active:
            self.steering.clear_safety_stop("operator said to go on")
            log("resume", step=st["steps"])
        return ev

    voice.FastSys1Client.classify, voice.VoiceDuplexStream.submit_wav = new_classify, new_submit
    stop = reflex.SteeringChannel.push_safety_stop

    def new_stop(self, reason, **data):
        ev = stop(self, reason, **data)
        log("stop", reason=reason, step=st["steps"])
        return ev

    reflex.SteeringChannel.push_safety_stop = new_stop
    reflex_push = reflex.SteeringChannel.push_reflex

    def new_reflex(self, kind, message, **data):
        ev = reflex_push(self, kind, message, **data)
        log("reflex", what=kind, message=message, step=st["steps"])
        return ev

    reflex.SteeringChannel.push_reflex = new_reflex
    from pyrualean.skydive import telemetry

    record = telemetry.SixClockTelemetry.record_reflex

    def new_record(self, kind, **data):
        log("servo", what=kind, data=data, step=st["steps"])
        return record(self, kind, **data)

    telemetry.SixClockTelemetry.record_reflex = new_record
    # The preemption reaches the arm where a motion call raises it.
    check = reflex.DuplexController.check_preempt

    def new_check(self, *args, **kw):
        try:
            return check(self, *args, **kw)
        except reflex.TurnPreempted as exc:
            log("halt", reason=exc.event.kind, step=st["steps"])
            raise

    reflex.DuplexController.check_preempt = new_check

    build = play.build_prompt

    def new_build(*args, **kw):
        log("agent_start")
        return build(*args, **kw)

    play.build_prompt = new_build

    # -- the operator ---------------------------------------------------------------------------
    r, w = os.pipe()
    os.dup2(r, 0)
    sys.stdin = os.fdopen(0, "r", closefd=False)

    def holds(cue) -> bool:
        if "lift" in cue and st["scene"] is not None:
            body, height = cue["lift"]
            z = float(st["scene"].data.body(body).xpos[2])
            if z - st["z0"].setdefault(body, z) < height:
                return False
        if "near" in cue:
            body, radius = cue["near"]
            scene = st["scene"]
            b, _, _ = joint_of(scene, body)
            if float(np.linalg.norm(scene.frame.point(scene.data.xpos[b])[:2] - tcps[-1][:2])) > radius:
                return False
        key, _, n = cue["when"].partition(":")
        if key == "now":
            return True
        if key == "step":
            return st["steps"] >= int(n)
        if key == "finish":
            return st["finishes"] >= int(n)
        if key == "closing":
            return st["closing"]
        return st[{"held": "held_n", "open": "open_n"}[key]] >= int(n)

    def operator() -> None:
        while st["scene"] is None or not tcps:
            time.sleep(0.01)
        for i, cue in enumerate(cues):
            st["closing"] = False
            st["held_n"] = st["open_n"] = 0
            while not holds(cue):
                time.sleep(0.005)
            time.sleep(float(cue.get("delay_s", 0)))
            if "wav" not in cue:
                what = "slide" if "slide" in cue else "slip"
                st["push"] = {**cue, "what": what, "body": cue[what]}
                while st["push"] is not None:
                    time.sleep(0.01)
                continue
            with wave.open(cue["wav"]) as wf:
                dur = wf.getnframes() / wf.getframerate()
            log("speech_start", cue=i, wav=cue["wav"], dur=dur, mode=cue["mode"], step=st["steps"])
            time.sleep(dur)
            log("speech_submit", cue=i, step=st["steps"])
            if a.turn_based:
                import httpx

                with open(cue["wav"], "rb") as fh:
                    text = httpx.post(a.turn_based + "/v1/audio/transcriptions", files={"file": fh}, trust_env=False, timeout=30).json()["text"]
                pending.append(f"[LIVE VOICE REDIRECT] {text}")
                log("transcript", text=pending[-1], step=st["steps"])
                continue
            os.write(w, f"/{cue['mode']} {cue['wav']}\n".encode())

    threading.Thread(target=operator, daemon=True).start()
    try:
        code = play.main(play_args)
    finally:
        log("end", steps=st["steps"], truth=st.get("truth"), finishes=st["finishes"])
        np.savez_compressed(a.rec / "states.npz", t=np.array(times), step=np.array(steps), qpos=np.array(qpos), tcp=np.array(tcps), opening=np.array(openings))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
