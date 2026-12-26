"""并排成片:左双工、右普通,同一时钟,1x 实时。
    python compose_pair.py DUPLEX_RUN NORMAL_RUN OUT.mp4 --model-label M --others RUN RUN [--only 5,20,end]
所有计数由两侧各自的 timeline.jsonl / states.npz 算出;--others 是另外的重复,只进结尾卡。
"""
import argparse
import bisect
import functools
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("left", type=Path); p.add_argument("right", type=Path); p.add_argument("out", type=Path)
p.add_argument("--model-label", required=True); p.add_argument("--others", type=Path, nargs=2)
p.add_argument("--only", default=""); a = p.parse_args()
W, H, FPS, CARD_S = 1920, 1080, 30, 9.0
FG, DIM, INK = (244, 246, 250), (170, 180, 196), (10, 14, 22)
VOICE, RED, GREEN, DIST = (255, 196, 84), (255, 92, 84), (98, 222, 158), (196, 150, 255)
GOAL = "put_the_bowl_on_the_plate"


@functools.lru_cache(None)
def f(size, bold=False):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular"), size, index=2)


class Side:
    """One run on its own clock, zero = the task is given to the agent."""
    def __init__(self, run):
        self.run = run
        ev = [json.loads(x) for x in open(run / "rec/timeline.jsonl", encoding="utf-8")]
        z = np.load(run / "rec/states.npz")
        one = lambda k: next((e for e in ev if e["kind"] == k), None)  # noqa: E731
        z0 = self.z0 = one("agent_start")["t"]
        self.T, self.STEP = z["t"] - z0, z["step"]
        sp, sub = one("speech_start"), one("speech_submit")
        self.wav, self.say, self.cmd = sp["wav"], sp["t"] - z0, sub["t"] - z0
        end_old = one("halt") or one("deliver")  # where the cancelled plan stops acting
        self.duplex = one("halt") is not None
        self.old_end = end_old["t"] - z0; self.step_cmd = sub["step"]; self.old_steps = end_old["step"] - sub["step"]
        self.new = float(self.T[bisect.bisect_right(self.T, self.old_end + .06)])
        self.fin = one("finish")["t"] - z0; self.ok = one("finish")["truth"][GOAL]
        d, de = one("disturb"), one("disturb_end"); self.dis = (d["t"] - z0, de["t"] - z0) if d else None

    def steps_after(self, t):
        i = bisect.bisect_right(self.T, min(t, self.old_end)) - 1
        return int(max(0, min(self.STEP[i] - self.step_cmd, self.old_steps)))

    def moving(self, t):
        i = bisect.bisect_right(self.T, t)
        return i > 1 and t - self.T[i - 1] < .13


def load(run):
    s = Side(run); fj = json.loads((run / "frames/frames.json").read_text()); s.U = fj["u"]
    return s


L, R = load(a.left), load(a.right)
END = max(L.fin, R.fin) + 2.0


@functools.lru_cache(8)
def pic(run, u):
    im = np.asarray(Image.open(run / f"frames/u{u:08.2f}.jpg").convert("RGB"))
    g = np.linspace(0, 1, H)[:, None]
    return Image.fromarray((im * (1 - .5 * np.clip((g - .6) / .3, 0, 1) - .4 * np.clip((.16 - g) / .16, 0, 1))[..., None]).astype(np.uint8))


def status(s, t):
    if t >= s.fin: return ("DONE" if s.ok else "MODEL SAYS DONE, CHECK FAILED"), GREEN if s.ok else RED
    if s.cmd < t < s.old_end: return ("STILL ON THE OLD PLAN" if s.moving(t) else "COMMAND WAITING, MODEL BUSY"), RED
    if s.moving(t): return "ARM MOVING", GREEN
    return ("STOPPED, REPLANNING" if s.cmd < t < s.new else "MODEL THINKING"), VOICE


def draw(im, s, x0, title, sub, t):
    u = s.U[min(int(round((t + s.z0) * FPS)), len(s.U) - 1)]; im.paste(pic(s.run, u), (x0, 0)); dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle((x0 + 28, 20, x0 + 86 + dr.textlength(sub, font=f(23)), 122), 16, fill=(*INK, 185))
    dr.text((x0 + 44, 26), title, font=f(44, True), fill=FG); dr.text((x0 + 46, 84), sub, font=f(23), fill=DIM)
    # counters
    y = 752
    dr.rounded_rectangle((x0 + 28, y, x0 + 932, H - 28), 20, fill=(*INK, 205))
    lab, c = status(s, t); dr.ellipse((x0 + 56, y + 27, x0 + 74, y + 45), fill=c); dr.text((x0 + 88, y + 16), lab, font=f(28, True), fill=FG)
    tt = f"{min(t, s.fin):.1f} s"; dr.text((x0 + 904 - dr.textlength(tt, font=f(28, True)), y + 16), tt, font=f(28, True), fill=GREEN if t >= s.fin and s.ok else FG)
    on = t >= s.cmd
    cells = [("time since the command", f"{min(t, s.fin) - s.cmd:.1f} s" if on else "-", FG),
             ("steps still run on the old plan", str(s.steps_after(t)) if on else "-", RED if on and s.steps_after(t) > 5 else FG),
             ("first move of the new plan", f"{s.new - s.cmd:.1f} s" if t >= s.new else ("..." if on else "-"), FG)]
    for i, (k, v, c) in enumerate(cells):
        x = x0 + 56 + i * 294; dr.text((x, y + 70), v, font=f(58, True), fill=c if on else DIM); dr.text((x, y + 146), k, font=f(20), fill=DIM)
    # activity strip, shared time scale
    X = lambda q: x0 + 56 + q / END * 848  # noqa: E731
    y1 = y + 204; dr.rounded_rectangle((X(0), y1, X(END), y1 + 26), 6, fill=(255, 255, 255, 28))
    for q in np.arange(0, min(t, s.fin), .1):
        c = (RED if s.cmd < q < s.old_end else GREEN) if s.moving(q) else (120, 104, 64)
        dr.rectangle((X(q), y1, X(q + .1), y1 + 26), fill=c)
    if t >= s.say: dr.rectangle((X(s.say), y1 - 10, X(min(t, s.cmd)), y1 - 4), fill=VOICE)
    if s.dis and t >= s.dis[0]: dr.rectangle((X(s.dis[0]), y1 - 10, X(s.dis[0]) + 6, y1 - 4), fill=DIST)
    x = x0 + 56
    for c, k in ((GREEN, "moving"), (RED, "old plan after the command"), ((120, 104, 64), "still, waiting for the model")):
        dr.rectangle((x, y1 + 42, x + 16, y1 + 58), fill=c); dr.text((x + 24, y1 + 34), k, font=f(20), fill=DIM); x += 46 + dr.textlength(k, font=f(20))
    # captions, just above the counters
    if s.say <= t < s.cmd + 2.2:
        tx = "No, put the bowl on the plate."; w = dr.textlength(tx, font=f(40, True)) + 60; x = x0 + 480 - w / 2
        dr.rounded_rectangle((x, 640, x + w, 736), 20, fill=(*INK, 225), outline=VOICE, width=3)
        dr.text((x + 30, 646), tx, font=f(40, True), fill=FG); dr.text((x + 32, 700), "operator, synthetic voice", font=f(20), fill=DIM)
    elif s.dis and s.dis[0] <= t < s.dis[0] + 2.6:
        tx = "Plate pushed away (scripted by us)"; w = dr.textlength(tx, font=f(32, True)) + 60; x = x0 + 480 - w / 2
        dr.rounded_rectangle((x, 664, x + w, 730), 18, fill=(*INK, 225), outline=DIST, width=3); dr.text((x + 30, 674), tx, font=f(32, True), fill=DIST)
    if s.duplex and s.old_end <= t < s.old_end + .9 or (not s.duplex and s.cmd <= t < s.old_end):
        for i in range(12): dr.rectangle((x0 + i, i, x0 + 959 - i, H - 1 - i), outline=(*RED, int(210 * (1 - i / 12))))


def frame(t):
    im = Image.new("RGB", (W, H), INK)
    draw(im, L, 0, "PyRUA-Duplex", "listens and can be interrupted while the arm moves", t)
    draw(im, R, 960, "Normal harness", "hears the command when its current code cell returns", t)
    dr = ImageDraw.Draw(im, "RGBA"); dr.rectangle((957, 0, 962, H), fill=INK)
    tx = f"{a.model_label} on both sides, same scene, same cue script, 1x real time"; w = dr.textlength(tx, font=f(21)) + 40
    dr.rounded_rectangle((960 - w / 2, 134, 960 + w / 2, 172), 12, fill=(*INK, 225)); dr.text((960 - w / 2 + 20, 138), tx, font=f(21), fill=FG)
    return im


def card():
    im = Image.new("RGB", (W, H), INK); dr = ImageDraw.Draw(im); y = 70
    dr.text((130, y), "One pair is an illustration, not a measurement", font=f(50, True), fill=FG); y += 78
    dr.text((130, y), "Two runs per side in total. The video shows pair 1, fixed before any run.", font=f(29), fill=DIM); y += 84
    runs = [("Duplex, pair 1 (shown)", L), ("Normal, pair 1 (shown)", R)] + ([("Duplex, pair 2", Side(a.others[0])), ("Normal, pair 2", Side(a.others[1]))] if a.others else [])
    xs = [130, 600, 850, 1130, 1420]
    for x, h in zip(xs, ["", "old-plan steps", "first new move", "command to done", "bowl on plate (LIBERO)"]): dr.text((x, y), h, font=f(25), fill=DIM)
    y += 48
    for n, s in runs:
        dr.line((130, y - 4, 1790, y - 4), fill=(50, 58, 74), width=2)
        for x, v in zip(xs, [n, str(s.old_steps), f"{s.new - s.cmd:.1f} s", f"{s.fin - s.cmd:.1f} s"]): dr.text((x, y + 6), v, font=f(32, x == 130), fill=FG)
        dr.text((xs[4], y + 6), "passed" if s.ok else "not passed", font=f(32), fill=GREEN if s.ok else RED); y += 62
    y += 26
    for r in ["Same trigger rule for the plate push: gripper holding the bowl within 24 cm of the plate. On the normal side it fired earlier,",
              "while the arm was still heading for the stove, so that side planned its move with the plate already displaced.",
              "The normal harness gets the same transcript with the next tool result, as the repository's own benchmark does for its baseline.",
              "It also asks for whole replies instead of streaming them, and has no visual servo; the sides differ in the harness, not only in listening.",
              "The physics pause while a model thinks. Voices are synthetic. Pictures re-rendered in Blender from the recorded states."]:
        dr.text((130, y), r, font=f(25), fill=DIM); y += 42
    return im


if a.only:
    for q in a.only.split(","): (card() if q == "end" else frame(float(q))).save(a.out.with_suffix(f".{q}.jpg"), quality=92)
    raise SystemExit
sr = 48000; audio = np.zeros((int((END + CARD_S) * sr), 2), np.float32)
for s, ch in ((L, 0), (R, 1)):  # each side's voice leans to its side
    with wave.open(s.wav) as wf: rate = wf.getframerate(); pcm = np.frombuffer(wf.readframes(wf.getnframes()), np.int16) / 32768
    x = np.interp(np.arange(int(len(pcm) * sr / rate)) / sr, np.arange(len(pcm)) / rate, pcm); i = int(s.say * sr)
    audio[i:i + len(x), ch] += x; audio[i:i + len(x), 1 - ch] += .35 * x
wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
with wave.open(wav, "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                       "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
for i in range(int(END * FPS)): ff.stdin.write(frame(i / FPS).tobytes())
c = card().tobytes()
for _ in range(int(CARD_S * FPS)): ff.stdin.write(c)
ff.stdin.close(); raise SystemExit(ff.wait())
