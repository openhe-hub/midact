"""Put pictures, speech and the event log of fastrua.play recordings together into one 1080p video, 1x real time.
    python compose.py one  RUN OUT.mp4 --view front --title TEXT [--note LINE ...] [--mb 3.8]
    python compose.py pair DUPLEX_RUN TURNS_RUN OUT.mp4 --view pair --others RUN RUN
    ... --only 3,12.5,end   writes stills instead
RUN holds timeline.jsonl, sim_events.jsonl, states.npz and frames_VIEW/ (cycles.sh).  After scripts/repro/compose_demo.py
and compose_pair.py.  Every number on screen is computed from the logs.
"""
import argparse
import bisect
import functools
import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["one", "pair"]); p.add_argument("paths", nargs="+", type=Path)
p.add_argument("--view", default="front"); p.add_argument("--title", default=""); p.add_argument("--note", action="append", default=[])
p.add_argument("--others", type=Path, nargs="*", default=[]); p.add_argument("--only", default=""); p.add_argument("--mb", type=float, default=3.8)
p.add_argument("--card", type=float, default=7.0); p.add_argument("--master", default="", help="keep the high quality version here, for the reel")
p.add_argument("--clean", action="store_true", help="reel shots: picture, spoken line and banner only; only the master is written")
p.add_argument("--from", dest="lo", type=float, default=0.0); p.add_argument("--to", dest="hi", type=float, default=0.0)
a = p.parse_args()
W, H, FPS = 1920, 1080, 30
MODEL = "Fast-RUA-27B-RL (open weights)"
FG, DIM, INK = (244, 246, 250), (170, 180, 196), (10, 14, 22)
VOICE, RED, GREEN, DIST = (255, 196, 84), (255, 92, 84), (98, 222, 158), (196, 150, 255)
WHAT = {"plate_1_main": "the plate is pushed away", "cream_cheese_1_main": "the box is knocked out of the gripper"}


@functools.lru_cache(None)
def f(size, bold=False, mono=False):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular"), size, index=7 if mono else 2)


def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)


class Take:
    """One recording on its own clock: zero = the first instruction is given to the agent."""
    def __init__(self, run, view=None):
        self.run, self.view = run, view
        ev = [json.loads(x) for x in open(run / "timeline.jsonl")] + [{**json.loads(x), "sim": 1} for x in open(run / "sim_events.jsonl")]
        z0 = next(e["t"] for e in ev if e["kind"] == "agent_start")
        for e in ev: e["t"] -= z0
        self.ev = ev = sorted(ev, key=lambda e: e["t"])
        z = np.load(run / "states.npz"); self.T, self.STEP = z["t"] - z0, z["step"]
        of = self.of
        self.end = max([e["t"] for e in of("done")] or [of("end")[0]["t"]]) + 1.8
        self.turn_based = bool(ev[[e["kind"] for e in ev].index("meta")]["args"].get("turn_based"))
        self.speech = [self._speech(e) for e in of("speech_start")]
        self.goals = [dict(t=0.0, text=of("agent_start")[0]["instruction"], src="typed", done=None, gone=1e9)]
        for e in of("instruction"):
            if not any(self.goals[-1]["t"] < d["t"] <= e["t"] for d in of("done")): self.goals[-1]["gone"] = e["t"]
            self.goals.append(dict(t=e["t"], text=e["text"].rstrip(".") + ".", src="spoken", done=None, gone=1e9, judge=e["judged_by"]))
        for e in of("done"):
            g = [g for g in self.goals if g["t"] < e["t"]][-1]; g["done"], g["ok"] = e["t"], e["success"]
        self.dist = [(e["t"], next((x["t"] for x in of("disturb_end") if x["t"] >= e["t"]), e["t"] + 1), e["what"], WHAT[e["body"]]) for e in of("disturb")]
        self.held = [(e["t"], next((x["t"] for x in of("released") if x["t"] > e["t"]), e["t"] + 3)) for e in of("held")]
        self.stm = []
        for i, e in enumerate(ev):
            if e["kind"] == "stmt":
                d = next((x for x in ev[i + 1:] if x["kind"] == "stmt_end"), None)
                self.stm.append(dict(a=e["t"], b=d["t"] if d else 1e9, cell=e["cell"], code=e["code"].strip("\n"), cut=bool(d and "Interrupted" in str(d["error"]))))
        if view: self.U = json.loads((run / f"frames_{view}/frames.json").read_text())["u"]; self.PX = json.loads((run / f"frames_{view}/frames.json").read_text())["gripper_px"]
        self.dojo = bool(ev[[e["kind"] for e in ev].index("meta")]["args"].get("dojo"))
        if self.dojo:  # a correction adds to the first instruction; one verdict closes both
            self.goals[0]["gone"] = 1e9; self.goals[0]["judge"] = "native"
            for g in self.goals[1:]: g["judge"] = "asked_on_top"
            for g in self.goals: g["done"], g["ok"] = self.goals[-1]["done"], self.goals[-1].get("ok")
        self._banners()

    def of(self, *k): return [e for e in self.ev if e["kind"] in k]

    def after(self, t):
        """Time of the first control step after t."""
        i = bisect.bisect_right(self.T, t)
        return float(self.T[min(i, len(self.T) - 1)])

    def _speech(self, e):
        b = next(x["t"] for x in self.of("speech_end") if x["cue"] == e["cue"])
        h = next((x for x in self.of("heard") if x["cue"] == e["cue"]), None)
        with wave.open(e["wav"]) as wf:
            rate = wf.getframerate(); pcm = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
        tr = next((x["text"].split("] ")[-1] for x in self.of("transcript") if x["t"] >= b), "")
        kind = h["intent"] if h else "INTERRUPT_REDIRECT"
        words = (h or {}).get("text") or tr
        s = dict(a=e["t"], b=b, pcm=pcm, rate=rate, kind=kind, heard=h["t"] if h else b, words=words if words[-1:] in ".!?" else words + ".")
        if kind in ("INTERRUPT_REDIRECT", "STOP") and not self.turn_based:
            br = next((x["t"] for x in self.of("stop_seen", "braked") if x["kind"] == "braked" and b <= x["t"] < b + 2), None)
            was = any(b - .15 < q < b + .3 for q in self.T)
            s["halt"] = br if was else None
        return s

    def _banners(self):
        B = self.banners = []
        for s in self.speech:
            if s["kind"] == "INTERRUPT_REDIRECT" and not self.turn_based:
                g = next((x for x in self.goals if x["t"] >= s["b"]), None)
                nxt = next((q["b"] for q in self.speech if q["a"] >= s["a"] and q is not s and q["kind"] in ("INTERRUPT_REDIRECT", "STOP")), 1e9)
                if s["halt"]:
                    B.append((s["halt"], s["halt"] + 2.3, RED, "INTERRUPTED BY VOICE", f"arm at rest {s['halt'] - s['b']:.2f} s after the sentence ended"))
                else: B.append((s["heard"], s["heard"] + 2.3, RED, *(("OLD PLAN CUT", "the arm had just ended a move; the rest did not run") if self.dojo else ("PLAN DROPPED BEFORE IT STARTED", "the model was still planning the previous correction"))))
                n = self.after((s["halt"] or s["heard"]) + .06)
                if g and n < nxt:
                    s["new"] = n; B.append((n, n + 2.0, GREEN, "NEW PLAN RUNNING", f"first motion {n - s['b']:.1f} s after the sentence ended"))
            elif s["kind"] == "CONTINUE_OK" and not any(abs(x[1] - s["heard"]) < .8 for x in self.held):
                B.append((s["heard"], s["heard"] + 2.4, VOICE, "HEARD, NOT A COMMAND", "encouragement does not interrupt the task"))
        for h0, h1 in self.held:
            s = [s for s in self.speech if s["b"] <= h0 + .3 and s["kind"] == "STOP"][-1]
            B.append((s["halt"] or h0, h1, RED, "SPOKEN STOP", f"arm at rest {(s['halt'] or h0) - s['b']:.2f} s after the word ended"))
            B.append((h1, h1 + 2.4, GREEN, "RELEASED BY VOICE", "the model carries on with the same task"))
        for t, te, _, text in self.dist: B.append((t, max(te, t + 2.0), DIST, "DISTURBANCE (scripted by us)", text))
        B.sort(key=lambda b: b[0])

    def moving(self, t):
        i = bisect.bisect_right(self.T, t)
        return i > 1 and t - self.T[i - 1] < .13

    def u(self, t): return self.U[max(0, min(int(round(t * FPS)), len(self.U) - 1))]

    def status(self, t):
        if any(x[0] <= t < x[1] for x in self.held): return "HOLDING STILL ON COMMAND", RED
        if self.moving(t): return "ARM MOVING", GREEN
        g = [g for g in self.goals if g["t"] <= t][-1]
        if g["done"] and g["done"] <= t: return "DONE, LISTENING", DIM
        i = bisect.bisect_right(self.T, t) - 1
        since = t - max(float(self.T[i]) if i >= 0 else 0, g["t"], *[x[1] for x in self.held if x[1] <= t])
        return (f"MODEL THINKING  {since:.1f} s", VOICE) if since > .4 else ("ARM MOVING", GREEN)


@functools.lru_cache(4)
def base(run, view, u, half=False):
    im = Image.open(run / f"frames_{view}/u{u:08.2f}.jpg").convert("RGB")
    if not half and im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
    h = im.size[1]; g = np.linspace(0, 1, h)[:, None]
    k = 1 - .5 * np.clip((g - (.6 if half else .78)) / .25, 0, 1) - .3 * np.clip((.12 - g) / .12, 0, 1)
    return Image.fromarray((np.asarray(im) * k[..., None]).astype(np.uint8))


@functools.lru_cache(4)
def wrist(run, view, u):
    q = run / f"frames_{view}/w_u{u:08.2f}.jpg"
    if not q.exists(): return None
    m = Image.new("L", (400, 300), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, 399, 299), 14, fill=255)
    return Image.open(q).convert("RGB").resize((400, 300)), m


def fit(dr, text, font, width):
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and dr.textlength(cur + " " + word, font=font) > width: lines.append(cur); cur = word
        else: cur = (cur + " " + word).strip()
    return lines + [cur]


def bubble(dr, s, t, cx, y, size, sub="operator, synthetic voice"):
    """The spoken line with a level meter; cx = centre."""
    big = f(size, True); w = max(dr.textlength(s["words"], font=big), dr.textlength(sub, font=f(22))) + 150; x = cx - w / 2
    dr.rounded_rectangle((x, y, x + w, y + size + 66), 24, fill=(*INK, 220), outline=(*VOICE, 255), width=3)
    q = int((t - s["a"]) * s["rate"])
    for i in range(5):
        seg = s["pcm"][max(0, q - 900 * (i + 1)):max(0, q - 900 * i)]; v = float(np.sqrt((seg ** 2).mean())) if t < s["b"] and len(seg) else 0
        hg = 6 + min(36, 230 * v); c = x + 34 + i * 13; dr.rounded_rectangle((c, y + 56 - hg, c + 7, y + 56 + hg), 3, fill=VOICE)
    dr.text((x + 118, y + 6), s["words"], font=big, fill=FG); dr.text((x + 120, y + size + 24), sub, font=f(22), fill=DIM)


def glow(dr, box, k, n=18):
    x0, y0, x1, y1 = box
    for i in range(n): dr.rectangle((x0 + i, y0 + i, x1 - 1 - i, y1 - 1 - i), outline=(*RED, int(210 * k * (1 - i / n))))


# ---- one take, full frame -----------------------------------------------------------------------
def hidden(k, t):
    n = int(round(t * FPS)); hit = []
    for q in range(max(0, n - 10), min(len(k.U), n + 11)):
        x, y = k.PX.get(f"{k.U[q]:.2f}", (9999, 9999)); hit.append(x < 860 and y < 400)
    return ease(sum(hit) / max(1, len(hit)))


def overlay(im, dr, k, t, held):
    """What the arm is doing, the banner and the spoken line."""
    lab, c = k.status(t); dr.ellipse((60, H - 76, 78, H - 58), fill=c); dr.text((92, H - 86), lab, font=f(26, True), fill=FG)
    b = next((b for b in reversed(k.banners) if b[0] <= t < b[1]), None)
    if b:
        q = ease((t - b[0]) / .16) * ease((b[1] - t) / .2); w = max(dr.textlength(b[3], font=f(44, True)), dr.textlength(b[4], font=f(26))) + 90
        x, y = 56, H - 350; box = (x - 4, y - 4, int(x + w) + 4, y + 142); under = im.crop(box)
        dr.rounded_rectangle((x, y, x + w, y + 138), 18, fill=(*INK, 225)); dr.rounded_rectangle((x, y, x + 12, y + 138), 6, fill=b[2])
        dr.text((x + 40, y + 12), b[3], font=f(44, True), fill=b[2]); dr.text((x + 42, y + 84), b[4], font=f(26), fill=FG)
        if q < 1: im.paste(Image.blend(under, im.crop(box), q), box[:2])
    s = next((s for s in reversed(k.speech) if s["a"] <= t < s["b"] + 1.6), None)
    if s:
        size = 50
        while dr.textlength(s["words"], font=f(size, True)) > 740: size -= 2
        bubble(dr, s, t, 960, H - 178, size)


def frame_one(k, t):
    u = k.u(t); im = base(k.run, k.view, u).copy(); dr = ImageDraw.Draw(im, "RGBA")
    hh = next((s["halt"] for s in k.speech if s.get("halt") and s["halt"] <= t < s["halt"] + .9), None); held = next((g for g in k.held if g[0] <= t < g[1]), None)
    if hh or held: glow(dr, (0, 0, W, H), 1.0 if held else 1 - ease((t - hh) / .9))
    if a.clean:
        dr.text((62, 44), a.title, font=f(54, True), fill=FG, stroke_width=2, stroke_fill=(*INK, 160))
        dr.text((64, 116), 'Isaac Sim, simulated time, uncut shot' if k.dojo else 'simulation, real time, uncut shot', font=f(24), fill=(214, 221, 232), stroke_width=1, stroke_fill=(*INK, 160))
        overlay(im, dr, k, t, held); return im
    clear = im.copy(); known = [g for g in k.goals if g["t"] <= t][-3:]
    tall = sum(38 * len(fit(dr, g["text"], f(27, True), 560)) + 8 for g in known)
    dr.rounded_rectangle((36, 26, 740, 160 + tall), 18, fill=(*INK, 160))
    dr.text((56, 38), a.title or "PyRUA-Duplex", font=f(36, True), fill=FG)
    dr.text((56, 92), f"{MODEL}  ·  {'Isaac Sim, simulated time' if k.dojo else 'simulation, 1x'}, one take", font=f(20), fill=DIM)
    ck = f"{int(t) // 60}:{t % 60:04.1f}"; dr.text((W - 56 - dr.textlength(ck, font=f(40, True)), 40), ck, font=f(40, True), fill=FG)
    y = 148
    for g in known:
        done, gone = g["done"] is not None and g["done"] <= t, g["gone"] <= t; on = not done and not gone; font = f(27, on)
        c = (GREEN if g.get("ok") else RED) if done else RED if gone else VOICE
        for j, line in enumerate(fit(dr, g["text"], font, 560)):
            if j == 0:
                if done and g["ok"]: dr.line([(60, y + 21), (68, y + 30), (82, y + 11)], fill=c, width=5)
                else: dr.ellipse((62, y + 13, 78, y + 29), fill=None if done or gone else c, outline=c, width=3)
            dr.text((98, y), line, font=font, fill=FG if on else DIM)
            if gone: dr.line((98, y + 22, 98 + dr.textlength(line, font=font), y + 22), fill=RED, width=3)
            y += 38
        y += 8
    q = 1 - .85 * hidden(k, t)
    if q < 1: im.paste(Image.blend(clear.crop((36, 26, 741, 420)), im.crop((36, 26, 741, 420)), q), (36, 26))
    wi = wrist(k.run, k.view, u); wx, wy = W - 456, H - 360
    if wi:
        dr.rounded_rectangle((wx - 3, wy - 3, wx + 402, wy + 302), 16, fill=(255, 255, 255, 90)); im.paste(wi[0], (wx, wy), wi[1])
        dr.rounded_rectangle((wx + 10, wy + 10, wx + 156, wy + 42), 8, fill=(*INK, 190)); dr.text((wx + 20, wy + 11), "wrist camera", font=f(20), fill=FG)
    past = [s for s in k.stm if s["a"] <= t]
    if past and t - past[-1]["b"] < 2.5:
        rows = []
        for s in [s for s in past if s["cell"] == past[-1]["cell"]]:
            live = t < s["b"]
            for raw in s["code"].split("\n"):
                for q in range(0, max(len(raw), 1), 42): rows.append((raw[q:q + 42], FG if live else (RED if s["cut"] else (150, 160, 176)), live))
        rows = rows[-6:]; x0 = W - 540
        dr.rounded_rectangle((x0, 106, W - 56, 158 + 28 * len(rows)), 16, fill=(*INK, 165))
        dr.text((x0 + 20, 114), "code written by the model, running line lit", font=f(18), fill=DIM); y = 148
        for tx, c, live in rows:
            if live: dr.rectangle((x0, y, x0 + 5, y + 26), fill=GREEN)
            dr.text((x0 + 20, y), tx, font=f(19, mono=True), fill=c); y += 28
    overlay(im, dr, k, t, held)
    X = lambda q: q / k.end * W  # noqa: E731
    dr.rectangle((0, H - 6, W, H), fill=(255, 255, 255, 40)); dr.rectangle((0, H - 6, X(t), H), fill=(255, 255, 255, 170))
    for s in k.speech: dr.rectangle((X(s["a"]), H - 12, X(s["b"]) + 3, H), fill=VOICE)
    for e in k.dist: dr.rectangle((X(e[0]), H - 12, X(e[0]) + 5, H), fill=DIST)
    return im


COMMON = ["Task checks are LIBERO's own. Every arm motion comes from code the model wrote during this take. The physics pause while the model thinks.",
          "The voice is synthetic and its timing is scripted. Listening: Whisper large-v3-turbo plus our keyword lists.",
          "Pictures were re-rendered in Blender from the recorded simulation states."]


def card_one(k):
    im = Image.blend(frame_one(k, k.end - .1), Image.new("RGB", (W, H), INK), .94); dr = ImageDraw.Draw(im); y = 110
    dr.text((150, y), "What happened in this take", font=f(54, True), fill=FG); y += 104
    last = [e for e in k.ev if e["kind"] == "end" and "truth" in e][-1]["truth"]
    for g in k.goals:
        res = ("replaced by a spoken correction", DIM) if g["done"] is None and g["gone"] < 1e8 else ("Passed when done" + (", still true at the end" if last.get(g.get("judge")) else ", not true at the end"), GREEN if last.get(g.get("judge")) else VOICE) if g.get("ok") else ("LIBERO check: not passed", RED)
        dr.text((150, y), g["text"], font=f(31, True), fill=FG); dr.text((1060, y + 1), res[0], font=f(29), fill=res[1]); y += 54
    y += 24; rows = []
    for s in k.speech:
        if s.get("halt"): rows.append(f"\"{s['words']}\"  arm at rest after {s['halt'] - s['b']:.2f} s" + (f", first new motion after {s['new'] - s['b']:.1f} s" if s.get("new") else ""))
        elif s.get("new"): rows.append(f"\"{s['words']}\"  {'cut just after an arm move' if k.dojo else 'arm was already still'}, first new motion after {s['new'] - s['b']:.1f} s")
    if k.dist: rows.append("The disturbances were scripted by us; the model was not told about them.")
    common = [COMMON[0].replace("LIBERO's own", "RoboDojo's own; the order on top is our check of the recorded poses"), COMMON[1],
              "Clock: 25 control steps are 1 s, plus the real waiting time; the simulator itself ran about 4 times slower. Pictures were re-rendered in Isaac Sim from the recorded states."] if k.dojo else COMMON
    for r in rows + a.note + common:
        for line in fit(dr, r, f(26), 1620): dr.text((150, y), line, font=f(26), fill=DIM); y += 39
        y += 7
    return im


# ---- two takes side by side ---------------------------------------------------------------------
class Side(Take):
    def __init__(self, run, view=None):
        super().__init__(run, view); s = self.speech[0]; self.say, self.cmd = s["a"], s["b"]
        self.old_end = next(e["t"] for e in self.of("instruction") if e["t"] > self.cmd) if self.turn_based else s["halt"]
        self.new = self.after(self.old_end + .06); at = lambda t: int(self.STEP[bisect.bisect_right(self.T, t) - 1])  # noqa: E731
        self.at = at; self.old_steps = at(self.old_end) - at(self.cmd); self.fin = self.of("done")[0]["t"]; self.ok = self.of("done")[0]["success"]

    def steps_after(self, t): return max(0, self.at(min(t, self.old_end)) - self.at(self.cmd))

    def status2(self, t):
        if t >= self.fin: return ("DONE" if self.ok else "CHECK NOT PASSED"), GREEN if self.ok else RED
        if self.cmd < t < self.old_end: return ("STILL ON THE OLD PLAN" if self.moving(t) else "COMMAND WAITING"), RED
        if self.moving(t): return "ARM MOVING", GREEN
        return ("STOPPED, REPLANNING" if self.cmd < t < self.new else "MODEL THINKING"), VOICE


def draw(im, s, x0, title, sub, q, end):
    """q: common clock, zero = the spoken line starts on both sides."""
    t = max(0, s.say + q); im.paste(base(s.run, s.view, s.u(t), True), (x0, 0)); dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle((x0 + 28, 20, x0 + 86 + dr.textlength(sub, font=f(22)), 120), 16, fill=(*INK, 185))
    dr.text((x0 + 44, 24), title, font=f(42, True), fill=FG); dr.text((x0 + 46, 80), sub, font=f(22), fill=DIM)
    y = 770; dr.rounded_rectangle((x0 + 28, y, x0 + 932, H - 24), 20, fill=(*INK, 205)); on = t >= s.cmd
    lab, c = s.status2(t); dr.ellipse((x0 + 56, y + 27, x0 + 74, y + 45), fill=c); dr.text((x0 + 88, y + 16), lab, font=f(28, True), fill=FG)
    n = s.steps_after(t) if on else 0
    for i, (kk, v, c) in enumerate([("since the sentence ended", f"{min(t, s.fin) - s.cmd:.1f} s" if on else "-", GREEN if t >= s.fin and s.ok else FG),
                                    ("steps still run on the old plan", str(n) if on else "-", RED if n > 15 else FG),
                                    ("first move of the new plan", f"{s.new - s.cmd:.1f} s" if t >= s.new else ("..." if on else "-"), FG)]):
        x = x0 + 56 + i * 294; dr.text((x, y + 62), v, font=f(56, True), fill=c if on else DIM); dr.text((x, y + 136), kk, font=f(20), fill=DIM)
    X = lambda v: x0 + 56 + (v + PRE) / (end + PRE) * 848  # noqa: E731
    y1 = y + 190; dr.rounded_rectangle((X(-PRE), y1, X(end), y1 + 26), 6, fill=(255, 255, 255, 28))
    for v in np.arange(-PRE, min(q, s.fin - s.say), .1):
        tt = v + s.say; c = (RED if s.cmd < tt < s.old_end else GREEN) if s.moving(tt) else (120, 104, 64); dr.rectangle((X(v), y1, X(v + .1), y1 + 26), fill=c)
    if q >= 0: dr.rectangle((X(0), y1 - 10, X(min(q, s.cmd - s.say)), y1 - 4), fill=VOICE)
    x = x0 + 56
    for c, kk in ((GREEN, "moving"), (RED, "old plan after the command"), ((120, 104, 64), "still, waiting for the model")):
        dr.rectangle((x, y1 + 40, x + 16, y1 + 56), fill=c); dr.text((x + 24, y1 + 32), kk, font=f(20), fill=DIM); x += 46 + dr.textlength(kk, font=f(20))
    if s.say <= t < s.cmd + 1.6: bubble(dr, s.speech[0], t, x0 + 480, 186, 38)
    if not s.turn_based and s.old_end <= t < s.old_end + .9 or s.turn_based and s.cmd <= t < s.old_end: glow(dr, (x0, 0, x0 + 960, H), 1, 12)


PRE = 5.0  # seconds shown before the spoken line


def frame_pair(L, R, t, end):
    im = Image.new("RGB", (W, H), INK); q = t - PRE
    draw(im, L, 0, "Duplex", "listens while the arm moves, can be interrupted", q, end); draw(im, R, 960, "Turn by turn", "hears the command when its running code has finished", q, end)
    dr = ImageDraw.Draw(im, "RGBA"); dr.rectangle((957, 0, 962, H), fill=INK)
    tx = "Fast-RUA-27B-RL on both sides  ·  same scene, same line at the same moment of the task  ·  1x"; w = dr.textlength(tx, font=f(21)) + 40
    dr.rounded_rectangle((960 - w / 2, 134, 960 + w / 2, 172), 12, fill=(*INK, 225)); dr.text((960 - w / 2 + 20, 138), tx, font=f(21), fill=FG)
    return im


def card_pair(L, R):
    im = Image.new("RGB", (W, H), INK); dr = ImageDraw.Draw(im); y = 80
    dr.text((130, y), "Two pairs, not a benchmark", font=f(50, True), fill=FG); y += 78
    dr.text((130, y), "The video shows pair 1; that was fixed before the runs. All four runs succeeded.", font=f(28), fill=DIM); y += 84
    xs = [130, 600, 860, 1160, 1470]
    for x, h in zip(xs, ["", "old-plan steps", "first new motion", "command to done", "LIBERO check"]): dr.text((x, y), h, font=f(25), fill=DIM)
    y += 48; o = [Side(r) for r in a.others]
    for n, s in zip(["Duplex, pair 1 (shown)", "Turn by turn, pair 1 (shown)", "Duplex, pair 2", "Turn by turn, pair 2"], [L, R, *o]):
        dr.line((130, y - 4, 1790, y - 4), fill=(50, 58, 74), width=2)
        for x, v in zip(xs, [n, str(s.old_steps), f"{s.new - s.cmd:.1f} s", f"{s.fin - s.cmd:.1f} s"]): dr.text((x, y + 6), v, font=f(30, x == 130), fill=FG)
        dr.text((xs[4], y + 6), "passed" if s.ok else "not passed", font=f(30), fill=GREEN if s.ok else RED); y += 62
    y += 26
    for r in ["Turn by turn: each reply is read whole, its code runs as one piece, and the transcript is handed over when that code ends.",
              "The two clips are lined up at the start of the spoken line. 20 control steps are one second of robot time.", *COMMON]:
        for line in fit(dr, r, f(25), 1660): dr.text((130, y), line, font=f(25), fill=DIM); y += 40
    return im


# ---- output -------------------------------------------------------------------------------------
if a.mode == "one":
    K = Take(a.paths[0], a.view); out = a.paths[1]; END = a.hi or K.end; draw_at, card = lambda t: frame_one(K, t), lambda: card_one(K)
    voices = [(s["a"], s, None) for s in K.speech]
else:
    L, R = Side(a.paths[0], a.view), Side(a.paths[1], a.view); out = a.paths[2]; tail = max(L.fin - L.say, R.fin - R.say) + 1.5; END = a.hi or PRE + tail
    draw_at, card = lambda t: frame_pair(L, R, t, tail), lambda: card_pair(L, R); voices = [(PRE, L.speech[0], None)]
    for n, s in (("L", L), ("R", R), *zip("lr", map(Side, a.others))): print(n, s.old_steps, round(s.old_end - s.cmd, 2), round(s.new - s.cmd, 2), round(s.fin - s.cmd, 2), s.ok)
if a.only:
    for q in a.only.split(","): (card() if q == "end" else draw_at(float(q))).save(out.with_suffix(f".{q}.jpg"), quality=90)
    raise SystemExit
sr = 48000; N = int((END - a.lo) * FPS); audio = np.zeros(int((N / FPS + a.card) * sr), np.float32)
for t, s, _ in voices:
    x = np.interp(np.arange(int(len(s["pcm"]) * sr / s["rate"])) / sr, np.arange(len(s["pcm"])) / s["rate"], s["pcm"]); i = int((t - a.lo) * sr)
    if 0 <= i < len(audio): audio[i:i + len(x)] += x[:len(audio) - i]
tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); wav = tmp / "a.wav"
with wave.open(str(wav), "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
FF = os.environ.get("FFMPEG", "ffmpeg"); master = Path(a.master) if a.master else tmp / "m.mp4"
from multiprocessing import Pool  # noqa: E402


def raw(i): return draw_at(a.lo + i / FPS).tobytes()


ff = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                       "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(master)], stdin=subprocess.PIPE)
with Pool(24) as pool:
    for b in pool.imap(raw, range(N), chunksize=8): ff.stdin.write(b)
if a.card:
    c = card().tobytes()
    for _ in range(int(a.card * FPS)): ff.stdin.write(c)
ff.stdin.close(); assert ff.wait() == 0
if a.clean: raise SystemExit
rate = int((a.mb * 1e6 * 8) / (N / FPS + a.card) * .97 - 56000); rate = min(rate, 6_000_000)
for n in (1, 2):
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(master), "-c:v", "libx264", "-preset", "veryslow", "-tune", "animation", "-b:v", str(rate), "-pass", str(n), "-passlogfile", str(tmp / "p"),
                    "-pix_fmt", "yuv420p", *(["-an", "-f", "null", "/dev/null"] if n == 1 else ["-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(out)])], check=True)
print(out, out.stat().st_size, "bytes", round(N / FPS + a.card, 1), "s", rate // 1000, "kbit/s")
