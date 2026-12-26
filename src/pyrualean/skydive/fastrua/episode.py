# Copyright 2026 my-skydive-robo contributors.  Licensed under the Apache License, Version 2.0 (see LICENSE).
# Extends and adapts rua_harness/runtime/episode.py and benches/session.py of Fast-RUA (https://github.com/roboterax/Fast-RUA),
# Copyright 2026 RobotEra Team, Apache License 2.0; changed as described below and in NOTICE.
"""A full-duplex episode on Fast-RUA's harness: streamed statements, interruptions, new instructions.

One turn: the request is streamed; every complete top-level statement of the ``python`` call runs in
Fast-RUA's sandboxed worker as soon as it has arrived, while the model goes on writing.  An utterance
(Duplex's ``SteeringChannel``) sets the shared ``preempt`` flag: the simulator ends the motion at its
next control step and brakes, the ``robot`` call ends the cell, the rest of the reply is cancelled, and
the next request carries what ran, what it returned and the operator's words with fresh pictures.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import httpx
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.benches.session import ROOT, SimServer, server_env
from rua_harness.kernel import host as kernel_host
from rua_harness.kernel.host import Stop
from rua_harness.runtime.episode import PICTURES_PER_TURN, Episode, _clip
from rua_harness.runtime.llm import read_usage

from ..reflex import SteeringChannel
from ..stream_parser import OpenAIToolCallStreamParser, StatementChunk, ToolCallEvent
from .shared import Shared

HERE = Path(__file__).resolve().parent
kernel_host.BOOT = (
    "import sys, importlib.util as u; sys.path.insert(0, sys.argv[3]); "
    f"s = u.spec_from_file_location('duplex_worker', {str(HERE / 'worker.py')!r}); "
    "m = u.module_from_spec(s); s.loader.exec_module(m); m.main(sys.argv[1:])")
INTERRUPTED = ("Interrupted: the operator spoke while this was running. The arm stopped where it was and the rest "
               "of the code did not run. Variables defined so far are kept.")
#: control steps each instruction gets: LIBERO-PRO's own limit for libero_goal
BUDGET = 300


class Timeline:
    def __init__(self, path: Path):
        self._fh, self._lock = open(path, "w", encoding="utf-8"), threading.Lock()

    def __call__(self, kind: str, **kw) -> None:
        with self._lock:
            self._fh.write(json.dumps({"t": time.monotonic(), "kind": kind, **kw}, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()


class Steering(SteeringChannel):
    """Duplex's channel, its pending flag mirrored into the block the simulator process reads."""

    def __init__(self, ctl: Shared, log):
        super().__init__()
        self.ctl, self.log = ctl, log

    def push_steering(self, text, **data):
        ev = super().push_steering(text, **data)
        self.ctl["preempt"] = 1
        self.log("steer", text=text, data=data, step=int(self.ctl["steps"]))
        return ev

    def push_safety_stop(self, reason, **data):
        ev = super().push_safety_stop(reason, **data)
        self.ctl["preempt"] = 1
        self.log("stop", text=reason, step=int(self.ctl["steps"]))
        return ev

    def resolve_pending_transcript(self, text=None, **kw):
        super().resolve_pending_transcript(text, **kw)
        self.log("transcript", text=text)

    def drain(self):
        items = super().drain()
        self.ctl["preempt"] = 0
        return items


class DuplexServer(SimServer):
    """Fast-RUA's simulator process, running ``sim_server.py`` instead of the benchmark's module."""

    def __init__(self, *args, extra_env: dict[str, str], **kw):
        super().__init__(*args, **kw)
        self.extra_env = extra_env

    def start(self) -> None:
        import socket

        ours, theirs = socket.socketpair()
        env = {**server_env(self.env_file, self.egl_device), **self.extra_env}
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen([self.python, str(HERE / "sim_server.py"), str(theirs.fileno())],
                                         pass_fds=(theirs.fileno(),), env=env, cwd=str(self.log_path.parent),
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        theirs.close()
        ours.settimeout(self.timeout_s)
        self.sock = ours


class DuplexSession(LiberoSession):
    def __init__(self, info, *, rec_dir: Path, hz: float, log, **kw):
        super().__init__(info, **kw)
        self.rec_dir, self.hz, self.log = rec_dir, hz, log
        self.ctl = Shared(str(rec_dir / "ctl.bin"), create=True)
        self.steering = Steering(self.ctl, log)
        self.budget = BUDGET
        self.stopped = threading.Event()  # a spoken stop is in force
        self.words: str | None = None  # the instruction in force, once it is no longer the task card's

    def start_server(self, log_path):
        self.server = DuplexServer(self.server_module, self.python, env_file=self.env_file,
                                   egl_device=self.egl_device, log_path=log_path, timeout_s=self.server_timeout_s,
                                   extra_env={"RUA_DUPLEX_REC": str(self.rec_dir), "RUA_DUPLEX_HZ": str(self.hz),
                                              "RUA_DUPLEX_CTL": str(self.rec_dir / "ctl.bin")})
        self.server.start()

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

    def new_instruction(self, text: str) -> dict:
        self.words = text
        self.host.facts["instruction"] = text  # what robot.task tells the model
        return self.call("new_goal", text=text, budget=self.budget)


class DuplexEpisode(Episode):
    """``voice``: a ``VoiceDuplexStream`` bound to the session's channel; ``expect_more()`` says whether
    another instruction may still come once one is done."""

    def __init__(self, session, settings, result_dir, *, log, voice=None, expect_more=lambda: False,
                 temperature=1.0, top_p=0.95, idle_wait_s=30.0, turn_based=False):
        super().__init__(session, settings, result_dir)
        self.log, self.voice, self.expect_more = log, voice, expect_more
        self.sampling = {"temperature": temperature, "top_p": top_p}
        self.idle_wait_s = idle_wait_s
        self.turn_based = turn_based  # the baseline: whole replies, and speech read when a cell has returned
        self.mail: queue.Queue = queue.Queue()  # turn_based: transcripts not read yet
        self.go_on = ""  # what released a spoken stop
        self.http = httpx.Client(trust_env=False, timeout=httpx.Timeout(600.0, connect=10.0))
        self.done: list[dict] = []
        self.requests: list[dict] = []

    # -- the loop --------------------------------------------------------------------------------
    def _loop(self) -> None:
        s, session = self.s, self.session
        self.log("agent_start", instruction=session.instruction)
        nudges = s.nudges
        while True:
            if session.steering.has_pending():
                self._take_interruption()
            if not self.mail.empty() and len(self.conv.messages) > 2:
                self._instruct(self.mail.get(), "The operator said while your code was running (it is authoritative and "
                               "replaces the earlier instruction)", "Your code ran to its end before you read this.")
            if session.over:
                success = bool(session.status.get("success"))
                self.done.append({"instruction": session.words or session.instruction, "success": success,
                                  "step": session.step})
                self.log("done", n=len(self.done), success=success, step=session.step)
                if not success or not self._next_instruction():
                    self.end = "episode_over"
                    return
                continue
            if self.turns >= s.max_turns:
                self.end = "turn_limit"
                return
            if self._agent_seconds() >= s.budget_s:
                self.end = "time_limit"
                return
            self.conv.trim()
            replied = self._turn()
            if self.finish is not None:
                self.end = "finish"
                return
            if replied is False:
                if nudges <= 0:
                    self.end = "no_tool_call"
                    return
                nudges -= 1
                self.conv.user(session.nudge_text())

    def _turn(self) -> bool | None:
        """One streamed reply and its cells.  False: it called no tool; None: nothing of it was kept."""
        self.turns += 1
        turn, parser = self.turns, OpenAIToolCallStreamParser(request_id=self.turns)
        events: queue.Queue = queue.Queue()
        stats: dict = {"turn": turn, "sent": time.monotonic()}
        body = {"model": self.s.model, "messages": self.conv.wire(), "tools": self.tools, "tool_choice": "auto",
                "max_tokens": self.s.max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}, **self.sampling}
        self.log("request", turn=turn, pictures=self.conv.live_counts()[0])
        cancelled = threading.Event()
        reader = threading.Thread(target=self._read, args=(body, parser, events, stats, cancelled), daemon=True)
        reader.start()
        self.turn_pictures = []
        cells: list[_Cell] = []
        cell: _Cell | None = None
        failed = None
        if self.turn_based:
            self._whole_reply(events, reader)
        steering = self.session.steering
        while True:
            if steering.has_pending() and not (cell and cell.stopped):
                if cell and not cell.closed:
                    cell.interrupt()
                cancelled.set()
                break
            try:
                item = events.get(timeout=0.01)
            except queue.Empty:
                continue
            if item is None:
                break
            if isinstance(item, Exception):
                failed = item
                break
            if isinstance(item, tuple):  # (StatementChunk, line)
                chunk, line = item
                if cell is None or cell.index != chunk.call_index:
                    self.cells += 1
                    cell = _Cell(self, chunk.call_index, self.cells)
                    cells.append(cell)
                cell.run(chunk.code, line)
                if cell.stopped or cell.error:
                    cancelled.set()
                    break
            elif isinstance(item, ToolCallEvent):
                if item.name == "python" and item.streamed and cell is not None and cell.index == item.call_index:
                    cell.close(item)
                else:
                    cells.append(_Other(self, item))
                    if item.name == "finish":
                        break
        cancelled.set()
        reader.join(timeout=5.0)
        stats["end"] = time.monotonic()
        self.requests.append(stats)
        self.log("reply", turn=turn, **{k: v for k, v in stats.items() if k != "turn"}, text=parser.content_text,
                 cancelled=stats.get("finish") is None)
        for k in self.tokens:
            self.tokens[k] += read_usage(stats.get("usage")).get(k, 0)
        self.rec.event({"kind": "reply", "turn": turn, "text": parser.content_text, "usage": stats.get("usage"),
                        "finish_reason": stats.get("finish")})
        if failed is not None:
            raise failed
        if not cells:
            if steering.has_pending():
                return None  # nothing had run: the reply is dropped, the operator's words follow
            self.conv.assistant(parser.content_text, [])
            return False
        calls = [{"id": parser.call_id_for(c.index), "type": "function",
                  "function": {"name": c.name, "arguments": c.arguments()}} for c in cells]
        self.conv.assistant(parser.content_text, calls)
        for call, c in zip(calls, cells):
            self.conv.tool(call["id"], c.result())
        if self.turn_pictures and not steering.has_pending():
            pics = self.turn_pictures[-PICTURES_PER_TURN:]
            self.conv.user("Pictures from robot.look() in this turn:", pics)
        self.session.pictures_shown()
        return True

    def _whole_reply(self, events, reader) -> None:
        """Turn-based: nothing runs before the reply has ended, and each cell runs as one piece."""
        reader.join()
        items = []
        while (item := events.get()) is not None:
            items.append(item)
        for item in items:
            if isinstance(item, ToolCallEvent) and item.name == "python" and item.streamed:
                first = next(i[0] for i in items if isinstance(i, tuple) and i[0].call_index == item.call_index)
                events.put((replace(first, code=item.arguments["code"]), 0))
                events.put(item)
            elif not isinstance(item, tuple):
                events.put(item)
        events.put(None)

    def _read(self, body, parser, events, stats, cancelled) -> None:
        """The reader thread: server-sent events in, complete statements (with their line) out."""
        found: dict[int, int] = {}
        try:
            with self.http.stream("POST", self.s.api_base.rstrip("/") + "/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"model server: HTTP {r.status_code} {r.read()[:300]!r}")
                for raw in r.iter_lines():
                    if cancelled.is_set():
                        return  # closing the connection makes vLLM drop the request
                    if not raw.startswith("data:") or raw[5:].strip() == "[DONE]":
                        continue
                    data = json.loads(raw[5:])
                    stats["usage"] = data.get("usage") or stats.get("usage")
                    for choice in data.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if "first_token" not in stats and (delta.get("content") or delta.get("tool_calls")):
                            stats["first_token"] = time.monotonic()
                        for ev in parser.feed_chunk(delta):
                            self._emit(ev, parser, events, stats, found)
                        if choice.get("finish_reason"):
                            stats["finish"] = choice["finish_reason"]
            stats["last_token"] = time.monotonic()
            for ev in parser.finalize(finish_reason=stats.get("finish")):
                self._emit(ev, parser, events, stats, found)
        except Exception as exc:  # noqa: BLE001 - handed to the episode
            if not cancelled.is_set():
                events.put(exc)
        finally:
            events.put(None)

    @staticmethod
    def _emit(ev, parser, events, stats, found) -> None:
        if isinstance(ev, StatementChunk):
            stats.setdefault("first_statement", time.monotonic())
            full = parser._slots[ev.call_index].extractor.splitter.full_code  # noqa: SLF001
            code = ev.code.strip("\n")
            at = max(0, full.find(code, found.get(ev.call_index, 0)))
            found[ev.call_index] = at + len(code)
            events.put((ev, full.count("\n", 0, at)))
        elif isinstance(ev, ToolCallEvent):
            events.put(ev)

    # -- new instructions ------------------------------------------------------------------------
    def _take_interruption(self) -> None:
        steering = self.session.steering
        steering.wait_pending_transcript(5.0)
        items = steering.drain()
        if any(e.kind == "safety_stop" for e in items):
            self.log("held", step=self.session.step)
            self.session.stopped.set()
            until = time.monotonic() + 60.0
            while self.session.stopped.is_set() and time.monotonic() < until and not steering.has_pending():
                time.sleep(0.01)
            self.log("released", step=self.session.step, by=self.go_on)
            if steering.has_pending():
                return self._take_interruption()  # another instruction instead of "continue"
            self._say(f"The operator said 'Stop.' and the arm stopped where it was. Now the operator says: "
                      f"{self.go_on!r} Go on with the same instruction: "
                      f"{self.session.words or self.session.instruction!r}.")
            return
        text = " ".join(e.message.split("] ", 1)[-1] for e in items if e.kind == "user_steer").strip()
        if not text:
            return
        self._instruct(text, "The operator interrupted with a new instruction (it is authoritative and replaces the "
                             "earlier one)", "The arm stopped where it was.")

    def _next_instruction(self) -> bool:
        if self.voice is None or not self.expect_more():
            return False
        self.log("idle")
        text, until = None, time.monotonic() + self.idle_wait_s
        while text is None and time.monotonic() < until:
            text = self.voice.pop_next_task(0.02)
        if not text:
            return False
        self._instruct(text, "The operator gives the next instruction (it is authoritative; the earlier task is done)",
                       "A new episode begins in the same scene, from where things are now.")
        return True

    def _instruct(self, text: str, lead: str, state: str) -> None:
        session = self.session
        judged = session.new_instruction(text)
        self.log("instruction", text=text, judged_by=judged.get("goal"), score=judged.get("score"), step=session.step)
        self._say(f"{lead}: {text!r}\n{state}", f" Step budget for this instruction: {self.session.budget} steps (now at step "
                  f"{session.step} of {session.step_limit}). The episode ends by itself the moment this instruction is done.")

    def _say(self, words: str, budget: str = "") -> None:
        """A user message with where the arm is and what the cameras see now."""
        session, host = self.session, self.session.host
        p = ", ".join(f"{v:.3f}" for v in host._tcp()[:3, 3])  # noqa: SLF001
        opening = max(0.0, min(1.0, host._width() / host.finger_stroke_m))  # noqa: SLF001
        pics = [self._keep(self.conv.picture(image, f"{cam} now", kind=f"now_{cam}"))
                for cam, image in session.frames().items()]
        self.conv.user(f"{words} Grasp point ({p}), gripper opening {opening:.2f}.{budget} Current pictures:", pics)

    def _wrap_up(self) -> None:
        super()._wrap_up()
        self.http.close()


class _Cell:
    """A ``python`` call run statement by statement; its text is what Fast-RUA's ``_cell`` returns."""

    name = "python"

    def __init__(self, ep: DuplexEpisode, index: int, number: int):
        self.ep, self.index, self.number = ep, index, number
        self.before, self.t0 = ep.session.step, time.monotonic()
        self.source: list[tuple[int, str]] = []
        self.out: list[str] = []
        self.calls: list[dict] = []
        self.error: str | None = None
        self.stopped = self.closed = self.restarted = False
        self.event: ToolCallEvent | None = None

    def _exec(self, head: dict, code: str):
        res = self.ep.kernel.run("\x00" + json.dumps(head) + "\n" + code)
        self.out.append(res.output)
        self.calls += res.calls
        self.error, self.stopped = res.error, res.stopped
        self.restarted = self.restarted or res.restarted
        return res

    def run(self, code: str, line: int) -> None:
        code = code.strip("\n")
        first = not self.source
        self.source.append((line, code))
        self.ep.log("stmt", cell=self.number, line=line, code=code, step=self.ep.session.step)
        self._exec({"line": line, "first": first}, code)
        if self.stopped and self.error and INTERRUPTED in self.error:
            self.error = INTERRUPTED
        self.ep.log("stmt_end", cell=self.number, error=self.error, stopped=self.stopped, step=self.ep.session.step)

    def close(self, event: ToolCallEvent) -> None:
        self.event = event
        if self.source and not self.error and not self.stopped:
            self._exec({"close": True, "line": 0}, "")
        self.closed = True

    def interrupt(self) -> None:
        """The operator spoke between two statements."""
        self.stopped, self.error = True, INTERRUPTED

    def arguments(self) -> str:
        """The code as written, or as far as it ran when the reply was cut there."""
        if self.event is not None:
            return self.event.raw_arguments
        lines: list[str] = []
        for line, code in self.source:
            lines += [""] * (line - len(lines)) + code.split("\n")
        return json.dumps({"code": "\n".join(lines)}, ensure_ascii=False)

    def result(self) -> str:
        ep, session = self.ep, self.ep.session
        for c in self.calls:
            ep.robot_calls[c["name"]] = ep.robot_calls.get(c["name"], 0) + 1
        text = "".join(self.out)
        if self.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + self.error
        text = _clip(text.strip("\n") or "(no output)")
        after = session.step
        status = [f"step {after} of {session.step_limit}", f"reply {ep.turns} of {ep.s.max_turns}"]
        if self.restarted:
            status.append("the Python session was restarted")
        text += "\n— " + " · ".join(status)
        if session.over:
            text += "\n" + session.over_text()
        ep.rec.cell(self.number, json.loads(self.arguments())["code"], {
            "output": "".join(self.out), "error": self.error, "stopped": self.stopped, "restarted": self.restarted,
            "seconds": round(time.monotonic() - self.t0, 2), "calls": self.calls, "step_before": self.before,
            "step_after": after, "turn": ep.turns})
        return text


class _Other:
    """``finish``, an unknown tool, or a call whose arguments could not be read: answered as Fast-RUA does."""

    def __init__(self, ep: DuplexEpisode, event: ToolCallEvent):
        self.ep, self.event, self.index, self.name = ep, event, event.call_index, event.name

    def arguments(self) -> str:
        return self.event.raw_arguments or "{}"

    def result(self) -> str:
        self.ep.log("tool", name=self.name, arguments=self.event.arguments)
        return self.ep._answer_inner({"function": {"name": self.name, "arguments": self.arguments()}})  # noqa: SLF001


def scratch(path: str | os.PathLike) -> Path:
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["BUDGET", "DuplexEpisode", "DuplexSession", "Timeline", "scratch", "ROOT"]
