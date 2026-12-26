# Copyright 2026 my-skydive-robo contributors.  Licensed under the Apache License, Version 2.0 (see LICENSE).
# Extends and adapts rua_harness/runtime/episode.py and xpl/session.py of Fast-RUA (https://github.com/roboterax/Fast-RUA),
# Copyright 2026 RobotEra Team, Apache License 2.0; changed as described below and in NOTICE.
"""The full-duplex episode on RoboDojo (Isaac Sim, two arms), inside XPolicyLab's policy server.

``play`` replaces ``rua_harness.runtime.episode.play``.  RoboDojo's client takes one action at a time from
the harness's ``Bridge``, so speech is looked at before every action: the motion ends there, the last joint
targets are held until the arms rest, and the cell ends as on LIBERO.  The benchmark has one instruction and
one verdict; a spoken correction is told to the model, and what the operator asked for is checked by us
afterwards from the recorded poses.
Times in timeline.jsonl are the simulator side's clock (sim_side.py): 25 control steps a second, plus the
real time spent waiting for the policy.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from rua_harness.kernel import host as kernel_host
from rua_harness.kernel.host import Stop
from rua_harness.runtime.episode import Settings
from rua_harness.xpl.session import RoboDojoSession

from ..voice import FastSys1Client, VoiceDuplexStream, WhisperAsrWorker
from .episode import INTERRUPTED, DuplexEpisode, Steering, Timeline

ARMS = ("left", "right")


class Clock:
    def __init__(self, folder: Path):
        self.folder = folder

    def __call__(self) -> float:
        try:
            c = json.loads((self.folder / "clock.json").read_text())
        except (OSError, ValueError):
            return 0.0
        return c["vt"] + (time.time() - c["wall"] if c["waiting"] else 0.0)


class DojoTimeline(Timeline):
    def __init__(self, path, clock):
        super().__init__(path)
        self.clock = clock

    def __call__(self, kind, **kw):
        super().__call__(kind, **{"t": round(self.clock(), 3), "wall": round(time.time(), 3), **kw})


class DojoSession(RoboDojoSession):
    def __init__(self, bridge, info, *, log):
        super().__init__(bridge, info)
        self.log = log
        self.ctl = {"preempt": 0, "steps": 0}
        self.steering = Steering(self.ctl, log)
        self.stopped = threading.Event()
        self.words = None
        self.budget = 0
        self.last = None  # the last action sent
        self.braking = False

    def open(self, settings, rec, attach):
        super().open(settings, rec, attach)
        send = self.host.act

        def act(action):
            if self.steering.has_pending() and not self.braking:
                self.log("stop_seen", step=self.step)
                self.brake(send)
                raise Stop(INTERRUPTED)
            self.last = action
            snap = send(action)
            self.ctl["steps"] = snap.step or 0
            return snap

        self.host.act = act
        task = self.host._task  # noqa: SLF001

        def told():
            info = task()
            if self.words:
                info.instruction = f"{info.instruction} Spoken correction by the operator: {self.words}"
            return info

        self.host._task = told  # noqa: SLF001

    def brake(self, send):
        """Hold the last joint targets until both arms rest (at most 8 steps)."""
        driver, n = self.host.driver, 0
        if self.last is None:
            return
        q = lambda s: np.concatenate([s.arms[a].joints for a in ARMS])  # noqa: E731
        was = q(self.host.snap)
        while n < 8:
            snap = send(self.last)
            n += 1
            now = q(snap)
            if n >= 2 and np.abs(now - was).max() < 0.002:
                break
            was = now
        driver.now = self.host.snap
        for arm in ARMS:
            driver.command[arm] = np.asarray(self.last[f"{arm}_arm_joint_state"], float)
        self.ctl["steps"] = self.host.snap.step or 0
        self.log("braked", steps=n, step=self.step)

    @property
    def status(self):
        return self.verdict or {}

    def dispatch(self, name, args, kwargs):
        if self.steering.has_pending():
            raise Stop(INTERRUPTED)
        self.log("call", name=name, args=kernel_host.brief(args, kwargs), step=self.step)
        try:
            out = super().dispatch(name, args, kwargs)
        finally:
            self.log("call_end", name=name, step=self.step)
            if self.steering.has_pending():
                raise Stop(INTERRUPTED)
        return out


class DojoEpisode(DuplexEpisode):
    def _instruct(self, text, lead, state):
        session = self.session
        session.words = text
        self.log("instruction", text=text, judged_by="operator", step=session.step)
        self._say("The operator interrupted with a spoken correction (it is authoritative; the rest of the "
                  f"original instruction still holds): {text!r}\n{state}")

    def _say(self, words, budget=""):
        session, host = self.session, self.session.host
        arms = []
        for arm in ARMS:
            p = ", ".join(f"{v:.3f}" for v in host.driver.grasp_pose(arm)[:3, 3])
            arms.append(f"{arm} grasp point ({p}), gripper {host.snap.arms[arm].gripper:.2f}")
        pics = [self._keep(self.conv.picture(image, f"{cam} now", kind=f"now_{cam}"))
                for cam, image in session.frames().items()]
        self.conv.user(f"{words} {'; '.join(arms)}. Step {session.step} of {session.step_limit}. Current pictures:", pics)


def play(bridge, info, cfg, result_dir) -> None:
    folder = Path(os.environ["PD_VOICE_DIR"])
    clock = Clock(folder)
    log = DojoTimeline(folder / "timeline.jsonl", clock)
    log("meta", args={"task": info.get("task_name"), "seed": info.get("eval_seed"), "layout": info.get("layout")})
    session = DojoSession(bridge, info, log=log)
    url = os.environ["PD_ASR_URL"]
    voice = VoiceDuplexStream(session.steering, sys1_client=FastSys1Client(url),
                              asr_worker=WhisperAsrWorker(asr_url=url, language="en"))
    ep = DojoEpisode(session, Settings.from_config(cfg), Path(result_dir), log=log, voice=voice)
    over = threading.Event()

    def speak(cue):
        log("speech_end", cue=cue["i"], step=session.step)
        ev = voice.submit_wav(cue["wav"], is_idle=False)
        words = ev.transcript
        if ev.intent in ("STOP", "CONTINUE_OK"):
            words = voice.asr_worker.transcribe(cue["wav"])[0]
        log("heard", cue=cue["i"], intent=ev.intent, action=ev.action_taken, ms=ev.fast_sys1_ms, text=words)

    def operator():
        """The simulator side decides when an utterance starts; it is handed over when it has ended."""
        done = set()
        while not over.is_set():
            for f in sorted(folder.glob("cue_*.json")):
                if f.name in done:
                    continue
                cue = json.loads(f.read_text())
                if clock() < cue["vt"] + cue["dur"]:
                    continue
                done.add(f.name)
                log("speech_start", t=cue["vt"], cue=cue["i"], wav=cue["wav"], dur=cue["dur"], step=cue["step"], block=cue["block"])
                threading.Thread(target=speak, args=(cue,), daemon=True).start()
            time.sleep(0.004)

    threading.Thread(target=operator, daemon=True).start()
    try:
        ep.run()
    finally:
        over.set()
        log("end", end=ep.end, done=ep.done, turns=ep.turns, errors=ep.errors + session.errors, verdict=session.status)
        (folder / "requests.json").write_text(json.dumps(ep.requests, indent=1))
