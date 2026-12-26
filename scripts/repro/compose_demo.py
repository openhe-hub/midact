"""把 Cycles 画面、录音、时间线合成一条成片(1x 实时,一镜到底)。
    python compose_demo.py RUN_DIR OUT.mp4 --model-label gpt-6.3-astra [--only 12,30] [--from S --to S] [--test-label TEXT]
RUN_DIR 下要有 rec/(voice_demo.py 的录制)和 frames/(render_cycles.py 的输出)。字幕上的数字全部由 timeline.jsonl 算出。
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
p.add_argument("run", type=Path); p.add_argument("out", type=Path)
p.add_argument("--model-label", required=True); p.add_argument("--test-label", default="")
p.add_argument("--only", default=""); p.add_argument("--no-card", action="store_true")
p.add_argument("--card-note", action="append", default=[])
p.add_argument("--mark", action="append", default=[], help="unplanned event found by looking at the states: SECONDS|TITLE|TEXT")
a = p.parse_args()
RD = (a.run / "voice").exists()  # a RoboDojo run (robodojo/to_demo.py)
SIM = "RoboDojo, Isaac Sim   ·   1x" if RD else "LIBERO simulation   ·   1x real time"
W, H, CARD_S = 1920, 1080, 7.0
FG, DIM = (244, 246, 250), (170, 180, 196)
VOICE, RED, GREEN, DIST = (255, 196, 84), (255, 92, 84), (98, 222, 158), (196, 150, 255)
INK = (10, 14, 22)

ev = [json.loads(x) for x in open(a.run / "rec/timeline.jsonl", encoding="utf-8")]
z = np.load(a.run / "rec/states.npz"); T, STEP = z["t"], z["step"]
fj = json.loads((a.run / "frames/frames.json").read_text()); FPS, U = fj["fps"], fj["u"]; PX = fj.get("gripper_px", {})
of = lambda *k: [e for e in ev if e["kind"] in k]  # noqa: E731
t0 = of("agent_start")[0]["t"]; t1 = of("finish")[-1]["t"] + 1.5
OFF = t0 if RD else 0  # RoboDojo frames are numbered from the first request
PANEL = 215 if RD else 0  # its room is white: darker panels
scene_ev, end = of("scene")[0], ev[-1]
EN = {"现在把奶油奶酪放进碗里": "Now put the cream cheese in the bowl.", "嗯，不错，继续。": "Mm, good, keep going.", "好，继续吧。": "OK, carry on.", "不错，继续!": "Good, keep going."}
norm = lambda s: s.replace(",", "，") if any("一" <= c <= "鿿" for c in s) else s  # noqa: E731

NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc"
@functools.lru_cache(None)
def f(size, bold=False, mono=False):
    return ImageFont.truetype(NOTO % ("Bold" if bold else "Regular"), size, index=7 if mono else 2)


# ---- what happened ----------------------------------------------------------------------------
speech = []
for e in of("speech_start"):
    sub = next(x for x in of("speech_submit") if x["cue"] == e["cue"])
    with wave.open(e["wav"]) as wf:
        rate = wf.getframerate(); pcm = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
    res = next((x for x in ev if x["t"] >= sub["t"] and x["kind"] in ("intent", "next_task")), None)
    it = res.get("intent", "NEXT") if res else "?"
    speech.append(dict(a=e["t"], b=sub["t"], pcm=pcm, rate=rate, intent=it, heard=res["t"] if res else 1e9, words=norm(res["text"]) if res else ""))
banners, goals = [], [[t0, scene_ev["language"], "typed", None]]
for s in speech:
    if s["intent"] == "INTERRUPT_REDIRECT":
        h = next(x for x in of("halt") if x["t"] >= s["b"])
        n = float(T[bisect.bisect_right(T, h["t"] + .06)])
        s["halt"], s["new"] = h["t"], n
        banners.append((h["t"], h["t"] + 2.6, RED, "INTERRUPTED BY VOICE", f"arm stopped {h['t'] - s['b']:.2f} s after the sentence ended"))
        banners.append((n, n + 2.0, GREEN, "NEW PLAN RUNNING", f"first motion {n - s['b']:.1f} s after the sentence ended"))
        goals[-1][3] = None if RD else "replaced"; goals.append([s["heard"], s["words"], "spoken", None])
    elif s["intent"] == "NEXT":
        goals.append([s["heard"], s["words"], "spoken", None])
    elif s["intent"] == "STOP":
        h = next(x for x in of("halt") if x["t"] >= s["b"]); r = next((x["t"] for x in of("resume") if x["t"] > h["t"]), h["t"] + 3)
        s["halt"] = h["t"]
        banners.append((h["t"], r, RED, "SPOKEN STOP", f"arm held {h['t'] - s['b']:.2f} s after the word ended"))
        n = float(T[bisect.bisect_right(T, r + .06)])
        banners.append((r, r + 2.4, GREEN, "SPOKEN RESUME", "stop released, the model continues the same task"))
    elif not any(abs(x["t"] - s["heard"]) < .6 for x in of("resume")):
        banners.append((s["heard"], s["heard"] + 2.4, VOICE, "HEARD, NOT A COMMAND", "encouragement does not interrupt the task"))
for e in of("disturb"):
    fin = next((x for x in of("disturb_end") if x["t"] >= e["t"]), None); te = fin["t"] if fin else e["t"] + 1
    what = "the plate is pushed away" if e["what"] == "slide" else "the box is knocked out of the gripper"
    banners.append((e["t"], max(te, e["t"] + 1.6), DIST, "DISTURBANCE (scripted by us)", what))
    fol = [x for x in of("servo") if e["t"] < x["t"] < te + 1.2 and x["what"].startswith("visual_servo")]
    if e["what"] == "slide" and fol:
        banners.append((max(te, e["t"] + 1.6), te + 3.4, GREEN, "VISUAL SERVO", "the arm follows the plate without a new model call"))
for k in a.mark:
    q, title, text = k.split("|"); banners.append((t0 + float(q), t0 + float(q) + 2.3, VOICE, title, text))
fins = of("finish")
for i, e in enumerate(fins):
    for g in [g for g in goals if g[0] <= e["t"]][-2 if RD else -1:]: g[3] = e
halts = [s["halt"] for s in speech if "halt" in s]
gate = [(x["t"], next((r["t"] for r in of("resume") if r["t"] > x["t"]), x["t"])) for x in of("stop")]
stm = []
for i, e in enumerate(ev):
    if e["kind"] == "stmt":
        d = next((x for x in ev[i + 1:] if x["kind"] == "stmt_end"), None)
        stm.append(dict(a=e["t"], b=d["t"] if d else 1e9, cell=e["cell"], code=e["code"].strip("\n"), cut=bool(d and d["preempted"])))
PRED = {"different textures": "native", "goes on top": "asked_on_top"} if RD else {"bowl on the plate": "put_the_bowl_on_the_plate", "奶酪放进碗": "put_the_cream_cheese_in_the_bowl", "wine bottle on top": "put_the_wine_bottle_on_top_of_the_cabinet"}
pred_of = lambda text: next((v for k, v in PRED.items() if k in text), None)  # noqa: E731


def moving(t):
    i = bisect.bisect_right(T, t)
    return i > 1 and t - T[i - 1] < .13


# ---- drawing ----------------------------------------------------------------------------------
@functools.lru_cache(4)
def base(u):
    im = Image.open(a.run / f"frames/u{u:08.2f}.jpg").convert("RGB")
    g = np.linspace(0, 1, H)[:, None]
    k = 1 - .55 * np.clip((g - .74) / .26, 0, 1) - .35 * np.clip((.12 - g) / .12, 0, 1)
    return Image.fromarray((np.asarray(im) * k[..., None]).astype(np.uint8))


@functools.lru_cache(4)
def wrist(u):
    im = Image.open(a.run / f"frames/w_u{u:08.2f}.jpg").convert("RGB").resize((400, 300))
    m = Image.new("L", (400, 300), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, 399, 299), 14, fill=255)
    return im, m


def fit(dr, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if dr.textlength(cur + ch, font=font) > width:
            cut = cur.rfind(" ")
            if cut > 0: lines.append(cur[:cut]); cur = cur[cut + 1:] + ch
            else: lines.append(cur); cur = ch
        else: cur += ch
    return lines + [cur]


def hidden(t):
    """0..1, how far the instruction list should be faded: smoothed over 0.7 s around t."""
    n = max(0, min(int(round((t - OFF) * FPS)), len(U) - 1)); hit = []
    for q in range(max(0, n - 10), min(len(U), n + 11)):
        x, y = PX.get(f"{U[q]:.2f}", (9999, 9999)); hit.append(x < 900 and y < 430)
    return ease(sum(hit) / len(hit))


def ease(x): x = min(max(x, 0), 1); return x * x * (3 - 2 * x)


def frame(t):
    u = U[min(int(round((t - OFF) * FPS)), len(U) - 1)]
    im = base(u).copy(); dr = ImageDraw.Draw(im, "RGBA")
    talk = next((s for s in speech if s["a"] <= t < s["b"]), None)
    # edge glow at a halt
    hh = next((h for h in halts if h <= t < h + .9), None)
    held = next((g for g in gate if g[0] <= t < g[1]), None)
    if hh or held:
        k = 1.0 if held else 1 - ease((t - hh) / .9)
        for i in range(18): dr.rectangle((i, i, W - 1 - i, H - 1 - i), outline=(*RED, int(210 * k * (1 - i / 18))))
    clear = im.copy()
    # header and instructions, faded while the gripper is behind them; on a soft panel as tall as the instruction list
    known = [g for g in goals if g[0] <= t][-2:]
    tall = sum(38 * len(fit(dr, g[1], f(27, True), 560)) + 8 for g in known)
    dr.rounded_rectangle((36, 26, 800, 160 + tall), 18, fill=(*INK, max(150, PANEL)))
    dr.text((56, 40), "PyRUA-Duplex", font=f(40, True), fill=FG)
    dr.text((56, 94), f"Model: {a.model_label}   ·   {SIM}, one take", font=f(22), fill=DIM)
    ck = f"{int(t - t0) // 60}:{(t - t0) % 60:04.1f}"
    if RD: dr.rounded_rectangle((W - 72 - dr.textlength(ck, font=f(40, True)), 36, W - 40, 100), 12, fill=(*INK, PANEL))
    dr.text((W - 56 - dr.textlength(ck, font=f(40, True)), 40), ck, font=f(40, True), fill=FG)
    # instructions, newest last
    y = 150
    for i, (_, text, src, res) in enumerate(known):
        on = i == len(known) - 1; done = isinstance(res, dict) and res["t"] <= t; gone = res == "replaced" and not on
        font = f(27, on and not done); col = FG if on and not done else DIM
        for j, line in enumerate(fit(dr, text, font, 560)):
            if j == 0:
                c = GREEN if done and res["truth"].get(pred_of(text) or "", False) else (RED if gone else (VOICE if not done else DIM))
                if done and c == GREEN:
                    dr.line([(60, y + 21), (68, y + 30), (82, y + 11)], fill=c, width=5)
                else: dr.ellipse((62, y + 13, 78, y + 29), fill=c if not done else None, outline=c, width=3)
            dr.text((98, y), line, font=font, fill=col)
            if gone: dr.line((98, y + 22, 98 + dr.textlength(line, font=font), y + 22), fill=RED, width=3)
            y += 38
        if done and c != GREEN:
            dr.text((98, y - 4), "model says done; LIBERO's check says not met", font=f(20), fill=DIM); y += 28
        y += 8
    k = 1 if RD else 1 - .82 * hidden(t)
    if k < 1: im.paste(Image.blend(clear.crop((36, 140, 801, 480)), im.crop((36, 140, 801, 480)), k), (36, 140))
    # wrist camera
    wi, wm = wrist(u); wx, wy = W - 56 - 400, H - 60 - 300
    dr.rounded_rectangle((wx - 3, wy - 3, wx + 402, wy + 302), 16, fill=(255, 255, 255, 90)); im.paste(wi, (wx, wy), wm)
    dr.rounded_rectangle((wx + 10, wy + 10, wx + 156, wy + 42), 8, fill=(*INK, 190)); dr.text((wx + 20, wy + 11), "wrist camera", font=f(20), fill=FG)
    # code that is running now
    past = [s for s in stm if s["a"] <= t]
    if past:
        rows = []
        for s in [s for s in past if s["cell"] == past[-1]["cell"]]:
            live = t < s["b"]
            for raw in s["code"].split("\n"):
                for q in range(0, max(len(raw), 1), 44): rows.append((raw[q:q + 44], FG if live else (RED if s["cut"] else (150, 160, 176)), live))
        rows = rows[-9:]; h = 60 + 32 * len(rows); x0 = W - 56 - 560
        dr.rounded_rectangle((x0, 110, W - 56, 110 + h), 16, fill=(*INK, max(168, PANEL)))
        dr.text((x0 + 20, 120), "code written by the model, running line lit", font=f(19), fill=DIM)
        y = 154
        for tx, c, live in rows:
            if live: dr.rectangle((x0, y, x0 + 5, y + 30), fill=GREEN)
            dr.text((x0 + 20, y), tx, font=f(22, mono=True), fill=c); y += 32
    # what the arm is doing
    if held: lab, c = "HOLDING STILL ON COMMAND", RED
    elif any(h <= t < h + .5 for h in halts): lab, c = "STOPPED BY VOICE", RED
    elif moving(t): lab, c = "ARM MOVING", GREEN
    else:
        i = bisect.bisect_right(T, t) - 1; since = t - max([float(T[max(i, 0)]), known[-1][0]] + [g[1] for g in gate if g[1] <= t])
        last = max([e["t"] for e in fins if e["t"] <= t], default=-1); newest = known[-1][0]
        lab, c = ("DONE" if RD else "DONE, LISTENING", DIM) if last > newest else (f"MODEL THINKING  {since:.1f} s", VOICE) if since > .4 or t - T[max(i, 0)] > .4 else ("ARM MOVING", GREEN)
    dr.ellipse((60, H - 76, 78, H - 58), fill=c); dr.text((92, H - 86), lab, font=f(26, True), fill=FG)
    # banner
    b = next((b for b in reversed(sorted(banners)) if b[0] <= t < b[1]), None)
    if b:
        k = ease((t - b[0]) / .16) * ease((b[1] - t) / .2) if not held else ease((t - b[0]) / .16)
        w = max(dr.textlength(b[3], font=f(46, True)), dr.textlength(b[4], font=f(27))) + 90
        x, y = 56, H - 300 - 60
        box = (int(x) - 4, y - 4, int(x + w) + 4, y + 146); under = im.crop(box)
        dr.rounded_rectangle((x, y, x + w, y + 142), 18, fill=(*INK, 225)); dr.rounded_rectangle((x, y, x + 12, y + 142), 6, fill=b[2])
        dr.text((x + 40, y + 14), b[3], font=f(46, True), fill=b[2]); dr.text((x + 42, y + 86), b[4], font=f(27), fill=FG)
        if k < 1: im.paste(Image.blend(under, im.crop(box), k), box[:2])
    # spoken line
    s = next((s for s in speech if s["a"] <= t < s["b"] + 2.2), None)
    if s:
        words = s["words"]; en = EN.get(words)
        sub = (en + "   " if en else "") + "(operator, synthetic voice)"; size = 54
        while dr.textlength(words, font=f(size, True)) > 760: size -= 2
        big = f(size, True); w = max(dr.textlength(words, font=big), dr.textlength(sub, font=f(24))) + 150; x = (W - w) / 2 - 20; y = H - 190
        x = min(max(x, 480), wx - 30 - w)
        dr.rounded_rectangle((x, y, x + w, y + 128), 24, fill=(*INK, 215), outline=(*VOICE, 255), width=3)
        q = int((t - s["a"]) * s["rate"])
        for i in range(5):
            seg = s["pcm"][max(0, q - 900 * (i + 1)):max(0, q - 900 * i)]; v = float(np.sqrt((seg ** 2).mean())) if talk and len(seg) else 0
            hgt = 6 + min(36, 230 * v); cx = x + 34 + i * 13
            dr.rounded_rectangle((cx, y + 52 - hgt, cx + 7, y + 52 + hgt), 3, fill=VOICE)
        dr.text((x + 118, y + 8 + (54 - size) * .7), words, font=big, fill=FG)
        dr.text((x + 120, y + 82), sub, font=f(24), fill=DIM)
    # progress line
    x = lambda q: (q - t0) / (t1 - t0) * W  # noqa: E731
    dr.rectangle((0, H - 6, W, H), fill=(255, 255, 255, 40)); dr.rectangle((0, H - 6, x(t), H), fill=(255, 255, 255, 170))
    for s in speech: dr.rectangle((x(s["a"]), H - 12, x(s["b"]) + 3, H), fill=VOICE)
    for e in of("disturb"): dr.rectangle((x(e["t"]), H - 12, x(e["t"]) + 5, H), fill=DIST)
    if a.test_label:
        dr.rectangle((0, 0, W, 34), fill=(170, 20, 20, 255)); dr.text((20, 2), a.test_label, font=f(22, True), fill=FG)
    return im


def card(bg):
    im = Image.blend(bg, Image.new("RGB", (W, H), INK), .94); dr = ImageDraw.Draw(im); y = 130
    dr.text((150, y), "What happened in this take", font=f(56, True), fill=FG); y += 110
    for g in goals[0 if RD else 1:]:
        e = g[3]; pr = pred_of(g[1]); ok = isinstance(e, dict) and e["truth"].get(pr, False)
        dr.text((150, y), g[1], font=f(34, True), fill=FG)
        dr.text((1060, y + 2), ("Order check (ours): " if RD and g is not goals[0] else "RoboDojo success check: " if RD else "LIBERO success check: ") + ("passed" if ok else "not passed"), font=f(30), fill=GREEN if ok else RED); y += 62
    y += 30
    rows = []
    for s in speech:
        if s["intent"] == "INTERRUPT_REDIRECT": rows.append(f"Spoken redirect: arm stopped {s['halt'] - s['b']:.2f} s after the sentence ended, first new motion after {s['new'] - s['b']:.1f} s")
        if s["intent"] == "STOP": rows.append(f"Spoken stop: arm held {s['halt'] - s['b']:.2f} s after the word ended")
    rows += ["The plate push and the knocked-out box were scripted by us; every arm motion came from the model's code and the controller.",
             "The physics pause while the model thinks (LIBERO advances only on arm actions).",
             "Voices are synthetic. Listening: Whisper large-v3-turbo plus our keyword lists for stop / redirect / carry on.",
             f"Model: {a.model_label}. Pictures re-rendered offline in Blender from the recorded simulation states."]
    if RD: rows[-4:] = [
        "The first instruction is the benchmark's own and leaves the order open. The operator names whichever block the robot lifts first.",
        "The benchmark judges the stack and both arms being home; the order on top is our own check from the recorded poses.",
        "Clock: 25 control steps = 1 s, plus real waiting time. Isaac Sim ran at about 0.8x real time while the arms moved; rendering time is left out.",
        "Voices are synthetic. Listening: Whisper small plus our keyword lists. The spoken hook for this benchmark is ours.",
        f"Model: {a.model_label}. Pictures re-rendered offline in Isaac Sim (RTX) from the recorded states."]
    if a.mark: rows.insert(-3, "Unplanned side effects: " + "; ".join(k.split("|")[2] for k in a.mark) + ".")
    rows[-3:-3] = a.card_note
    for r in rows:
        for line in fit(dr, r, f(27), 1620): dr.text((150, y), line, font=f(27), fill=DIM); y += 42
        y += 8
    return im


if a.only:
    for q in a.only.split(","):
        (card(frame(t1)) if q == "end" else frame(t0 + float(q))).save(a.out.with_suffix(f".{q}.jpg"), quality=92)
    raise SystemExit
sr = 48000; cs = 0 if a.no_card else CARD_S
audio = np.zeros(int((t1 - t0 + cs) * sr), np.float32)
for s in speech:
    n = int(len(s["pcm"]) * sr / s["rate"]); x = np.interp(np.arange(n) / sr, np.arange(len(s["pcm"])) / s["rate"], s["pcm"])
    i = int((s["a"] - t0) * sr); audio[i:i + n] += x[:max(0, len(audio) - i)]
wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
with wave.open(wav, "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                       "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
im = None
for i in range(int((t1 - t0) * FPS)):
    im = frame(t0 + i / FPS); ff.stdin.write(im.tobytes())
if cs:
    c = card(im).tobytes()
    for _ in range(int(cs * FPS)): ff.stdin.write(c)
ff.stdin.close(); raise SystemExit(ff.wait())
