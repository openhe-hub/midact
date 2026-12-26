"""Run one full-duplex LIBERO episode with Fast-RUA-27B, with timed utterances.

    python -m pyrualean.skydive.fastrua.play --task libero_goal_t1 --seed 40 --out DIR --cues cues.json

cues.json: a list, run in order.  Each has "wav" (a file) or "text", "mode" ("redirect" or "next"), "when"
and optionally "delay_s".  when: "closing" (the gripper starts to close, counted from the previous cue
on), "holding:N" / "moving:N" (N control steps in a row moving with something held / moving, counted from the previous cue on),
"step:N", "done:N" (N instructions completed), "now".  An utterance is spoken from the moment its
condition holds and handed over when it ends, as a microphone with an endpointer would; the arm keeps
moving meanwhile.  "text" cues skip speech recognition (for tests).
A cue with "slide" or "slip" (a body's name) is a scripted disturbance instead: {"slide": BODY, "dxy": [x, y],
"steps": N} pushes the object over the table, {"slip": BODY, "steps": N} lets a held object drop.  Any cue
may also ask for "near": [BODY, metres] (gripper's distance over the table) and "lift": [BODY, metres].
After a spoken stop, an utterance classified CONTINUE_OK releases the arm (the release is ours: Duplex has none).
--turn-based: the same model without Duplex: a reply is read whole before its code runs, and speech reaches
the model once the running code has ended.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import wave
from pathlib import Path

from rua_harness.benches.run import settings_for

from ..voice import FastSys1Client, VoiceDuplexStream, WhisperAsrWorker
from .shared import BODIES
from .episode import BUDGET, DuplexEpisode, DuplexSession, Timeline, scratch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="libero_goal_t1")
    p.add_argument("--seed", type=int, default=40)
    p.add_argument("--out", required=True)
    p.add_argument("--cues")
    p.add_argument("--api-base", default="http://127.0.0.1:18080/v1")
    p.add_argument("--model", default="fast-rua-qwen27b")
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--asr-url", default="http://127.0.0.1:18456")
    p.add_argument("--egl", default="1")
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--steps", type=int, default=BUDGET, help="control steps each instruction gets")
    p.add_argument("--turn-based", action="store_true")
    p.add_argument("--budget-s", type=float, default=600.0)
    a = p.parse_args()
    out = scratch(a.out)
    os.environ.setdefault("OPENAI_API_KEY", "local-eval")
    cues = json.loads(Path(a.cues).read_text()) if a.cues else []
    pushes = [{"what": k, "body": c[k], "dxy": c.get("dxy"), "steps": c["steps"], "note": c.get("note", "")}
              for c in cues for k in ("slide", "slip") if k in c]
    (out / "disturb.json").write_text(json.dumps(pushes))
    log = Timeline(out / "timeline.jsonl")
    log("meta", args=vars(a), cues=cues)
    settings = settings_for("libero", a.task, None, [
        f"api_base={a.api_base}", f"model={a.model}", f"sam3_url={a.sam3_url}", "reasoning_effort=", "depth=true",
        f"max_turns={a.max_turns}", f"budget_s={a.budget_s}", "images_max=20", "images_low=14"])
    session = DuplexSession({"task_name": a.task, "eval_seed": a.seed}, rec_dir=out, hz=a.hz, log=log,
                            python=os.environ["RUA_HARNESS_LIBERO_PYTHON"],
                            env_file=os.environ.get("RUA_HARNESS_LIBERO_ENV"), egl_device=a.egl, profile="libero")
    spoken = any("wav" in c for c in cues)
    voice = VoiceDuplexStream(session.steering, sys1_client=FastSys1Client(a.asr_url) if spoken else None,
                              asr_worker=WhisperAsrWorker(asr_url=a.asr_url, language="en") if spoken else None)
    session.budget = a.steps
    left = [len(cues)]
    ep = DuplexEpisode(session, settings, out / "records", log=log, voice=voice, expect_more=lambda: left[0] > 0,
                       temperature=a.temperature, top_p=a.top_p, turn_based=a.turn_based)
    over = threading.Event()

    def operator() -> None:
        ctl = session.ctl
        while ep.conv is None or len(ep.conv.messages) < 2:
            time.sleep(0.02)
        z0 = {b: ctl[f"{b}.z"] for b in BODIES}
        pushed = 0

        def there(cue) -> bool:
            if "near" in cue:
                b, r = cue["near"]
                if ((ctl["wx"] - ctl[f"{b}.x"]) ** 2 + (ctl["wy"] - ctl[f"{b}.y"]) ** 2) ** 0.5 > r:
                    return False
            return "lift" not in cue or ctl[cue["lift"][0] + ".z"] - z0[cue["lift"][0]] >= cue["lift"][1]

        for i, cue in enumerate(cues):
            closings, since = ctl["closings"], ctl["steps"]
            key, _, n = cue["when"].partition(":")
            ready = {"now": lambda: True, "step": lambda: ctl["steps"] >= int(n),
                     "closing": lambda: ctl["closings"] > closings, "holding": lambda: min(ctl["holding_run"], ctl["steps"] - since) >= int(n),
                     "moving": lambda: min(ctl["moving_run"], ctl["steps"] - since) >= int(n), "done": lambda: len(ep.done) >= int(n)}[key]
            while not (ready() and there(cue)):
                if over.is_set():
                    log("cue_unused", cue=i)
                    return
                time.sleep(0.005)
            time.sleep(float(cue.get("delay_s", 0)))
            if "mode" not in cue:
                pushed += 1
                ctl["disturb"] = pushed
                while ctl["disturbed"] < pushed and not over.is_set():
                    time.sleep(0.005)
                left[0] -= 1
                continue
            idle = cue["mode"] == "next"
            if "wav" in cue:
                with wave.open(cue["wav"]) as wf:
                    dur = wf.getnframes() / wf.getframerate()
                log("speech_start", cue=i, wav=cue["wav"], dur=dur, mode=cue["mode"], step=int(ctl["steps"]))
                time.sleep(dur)
                log("speech_end", cue=i, step=int(ctl["steps"]))
                if a.turn_based and not idle:
                    text = voice.asr_worker.transcribe(cue["wav"])[0]
                    log("transcript", text=text)
                    ep.mail.put(text)
                    left[0] -= 1
                    continue
                ev = voice.submit_wav(cue["wav"], is_idle=idle)
            else:
                log("speech_end", cue=i, mode=cue["mode"], step=int(ctl["steps"]))
                ev = voice.submit_text(cue["text"], is_idle=idle)
            words = ev.transcript
            if "wav" in cue and ev.intent in ("STOP", "CONTINUE_OK"):  # Duplex keeps no words for these
                words = voice.asr_worker.transcribe(cue["wav"])[0]
            log("heard", cue=i, intent=ev.intent, action=ev.action_taken, ms=ev.fast_sys1_ms, text=words)
            if ev.intent == "CONTINUE_OK" and session.stopped.is_set():
                ep.go_on = words
                session.steering.clear_safety_stop("the operator said to go on")
                session.stopped.clear()
            left[0] -= 1

    threading.Thread(target=operator, daemon=True).start()
    try:
        ep.run()
    finally:
        over.set()
        log("end", end=ep.end, done=ep.done, turns=ep.turns, errors=ep.errors + session.errors)
        (out / "requests.json").write_text(json.dumps(ep.requests, indent=1))
    print(json.dumps({"end": ep.end, "done": ep.done, "turns": ep.turns, "errors": ep.errors + session.errors}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
