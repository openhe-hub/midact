"""Policy-server side of the spoken redirect in RoboDojo (ours; copied into XPolicyLab/policy/PyRUA_Lean).

XPolicyLab's adapter starts `play_episode` without a steering channel.  `voice_stream()` builds the one
`pyrualean play --voice-asr-url` would build, and an operator thread submits a WAV when the simulator side
(sim_side.py) says the utterance is over.  Events go to $PD_VOICE_DIR/timeline.jsonl; times are the
simulator side's clock ("vt": motion at 25 Hz plus the real time spent waiting for the policy).
"""
import json
import os
import threading
import time
from pathlib import Path

DIR = Path(os.environ["PD_VOICE_DIR"]) if os.environ.get("PD_VOICE_DIR") else None
_lock = threading.Lock()


def clock() -> tuple[float, int]:
    try:
        c = json.loads((DIR / "clock.json").read_text())
    except (OSError, ValueError):
        return 0.0, 0
    return c["vt"] + (time.time() - c["wall"] if c["waiting"] else 0.0), c["step"]


def log(kind, **kw):
    vt, step = clock()
    with _lock, open(DIR / "timeline.jsonl", "a") as fh:
        fh.write(json.dumps({"ev": kind, "vt": round(vt, 3), "wall": round(time.time(), 3), "step": step, **kw}, ensure_ascii=False, default=str) + "\n")


def _wrap(cls, name, before=None, after=None):
    inner = getattr(cls, name)

    def outer(self, *a, **kw):
        if before:
            before(self, *a, **kw)
        res = inner(self, *a, **kw)
        if after:
            after(self, res, *a, **kw)
        return res

    setattr(cls, name, outer)


def voice_stream():
    if DIR is None:
        return None
    from pyrualean import arms
    from pyrualean.skydive import hooks, reflex, telemetry, voice

    _wrap(hooks.StreamingCellSession, "execute_statement",
          before=lambda s, code: log("stmt", cell=s.cell_index, code=code),
          after=lambda s, ok, code: log("stmt_end", cell=s.cell_index, ok=bool(ok), preempted=s.preempted_event is not None))
    _wrap(arms.ArmToolkit, "execute_tool",
          before=lambda s, name, args: log("cell", code=args.get("code")) if name == "python" else log("finish", arguments=args),
          after=lambda s, res, name, args: log("cell_end", error="exception" in res.result or "error" in res.result) if name == "python" else None)
    _wrap(reflex.SteeringChannel, "push_steering", after=lambda s, r, text, **d: log("steer", text=text, data=d))
    _wrap(reflex.SteeringChannel, "resolve_pending_transcript", after=lambda s, r, text=None, **d: log("transcript", text=text))
    _wrap(reflex.SteeringChannel, "push_safety_stop", after=lambda s, r, reason, **d: log("stop", reason=reason))
    _wrap(reflex.SteeringChannel, "push_reflex", after=lambda s, r, kind, message, **d: log("reflex", what=kind, message=message))
    _wrap(telemetry.SixClockTelemetry, "record_reflex", after=lambda s, r, kind, **d: log("servo", what=kind, data=d))
    _wrap(voice.FastSys1Client, "classify",
          after=lambda s, r, wav, **d: log("intent", intent=r.intent, text=r.raw.get("transcript"), ms=r.latency_ms, error=r.raw.get("classify_error")))
    check = reflex.DuplexController.check_preempt

    def new_check(self, *a, **kw):
        try:
            return check(self, *a, **kw)
        except reflex.TurnPreempted as exc:
            log("halt", reason=exc.event.kind)
            raise

    reflex.DuplexController.check_preempt = new_check
    url = os.environ["PD_ASR_URL"]
    stream = voice.VoiceDuplexStream(
        reflex.SteeringChannel(), sys1_client=voice.FastSys1Client(url), asr_worker=voice.WhisperAsrWorker(asr_url=url)
    )

    def operator():
        done = set()
        while True:
            for f in sorted(DIR.glob("cue_*.json")):
                if f in done:
                    continue
                cue = json.loads(f.read_text())
                if clock()[0] < cue["vt"] + cue["dur"]:
                    continue
                done.add(f)
                log("speech_submit", cue=cue["i"], wav=cue["wav"])
                threading.Thread(target=stream.submit_wav, args=(cue["wav"],), daemon=True).start()
            time.sleep(0.005)

    threading.Thread(target=operator, daemon=True).start()
    from pyrualean import play

    build = play.build_prompt

    def new_build(*a, **kw):  # the prompt is ready: SAM3 is loaded and the first request follows
        log("agent_start")
        return build(*a, **kw)

    play.build_prompt = new_build
    return stream
