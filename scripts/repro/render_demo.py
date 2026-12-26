"""Render a voice_demo.py recording to MP4: simulator view, speech on the audio track, live captions.

Video time is wall-clock time of the run (1x), from the start of the agent to its last finish.  The
frames are drawn afterwards from the recorded qpos, so rendering costs the run nothing.
    python render_demo.py REC_DIR OUT.mp4 --model-label "gpt-6.3-astra" [--test-label TEXT] [--fps 20]
"""
import argparse
import bisect
import json
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pyrualean.hosts.libero_scene import LiberoScene

p = argparse.ArgumentParser()
p.add_argument("rec", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--model-label", required=True)
p.add_argument("--test-label", default="")
p.add_argument("--fps", type=int, default=20)
p.add_argument("--only", default="", help="render just these seconds as PNG (comma separated), for checks")
p.add_argument("--metrics", action="store_true", help="print the latencies as JSON and stop")
a = p.parse_args()

W, H, SW, SH, TOP = 1920, 1080, 1280, 848, 60
BG, PANEL, FG, DIM = (17, 20, 26), (27, 31, 40), (232, 236, 242), (134, 143, 158)
BLUE, RED, GREEN, AMBER = (96, 165, 250), (248, 97, 97), (74, 210, 140), (247, 190, 80)

ev = [json.loads(line) for line in open(a.rec / "timeline.jsonl", encoding="utf-8")]
z = np.load(a.rec / "states.npz")
T, Q, STEP = z["t"], z["qpos"], z["step"]
meta, scene_ev, end = ev[0], next(e for e in ev if e["kind"] == "scene"), ev[-1]
opt = lambda name: meta["argv"][meta["argv"].index(name) + 1]  # noqa: E731
of = lambda *k: [e for e in ev if e["kind"] in k]  # noqa: E731
t0 = of("agent_start")[0]["t"]
t1 = (of("finish")[-1]["t"] if of("finish") else end["t"]) + 2.5
CARD_S = 5.0

# -- what was going on, by time -----------------------------------------------------------------
speech = []
for e in of("speech_start"):
    sub = next((x for x in of("speech_submit") if x["cue"] == e["cue"]), None)
    if sub is None:
        continue
    with wave.open(e["wav"]) as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        rate = wf.getframerate()
    kind = "transcript" if e["mode"] == "wav" else "next_task"
    heard = next((x for x in of(kind) if x["t"] >= sub["t"]), None)
    words = (heard["text"] or "").split("] ", 1)[-1] if heard else ""
    speech.append(dict(a=e["t"], b=sub["t"], mode=e["mode"], pcm=pcm, rate=rate, heard=heard["t"] if heard else 1e9, words=words))
halts = []
for h in of("halt"):
    s = [x for x in speech if x["mode"] == "wav" and x["b"] - 0.05 <= h["t"]]
    if h["reason"] == "user_steer" and s and not any(x["cue"] is s[-1] for x in halts):
        halts.append(dict(t=h["t"], cue=s[-1], step=h["step"]))
new_motion = []  # the first native action after each spoken command took effect
for s in speech:
    h = next((h["t"] for h in halts if h["cue"] is s), s["heard"])
    i = bisect.bisect_right(T, h + 0.06)
    if i < len(T):
        new_motion.append(dict(t=float(T[i]), cue=s))
if a.metrics:
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    out = []
    for s in speech:
        h = next((h for h in halts if h["cue"] is s), None)
        n = next((n for n in new_motion if n["cue"] is s), None)
        i = bisect.bisect_right(T, s["b"]) - 1
        out.append({
            "mode": s["mode"], "transcript": s["words"], "speech_start_s": r3(s["a"] - t0), "submitted_s": r3(s["b"] - t0),
            "arm_moving_at_submit": bool(s["b"] - T[i] < 0.12), "transcript_ready_after_submit_s": r3(s["heard"] - s["b"]),
            "motion_stopped_after_submit_s": r3(h["t"] - s["b"]) if h else None,
            "actions_between_submit_and_stop": int(h["step"] - STEP[i]) if h else None,
            "first_new_motion_after_submit_s": r3(n["t"] - s["b"]) if n else None,
        })
    print(json.dumps({"cues": out, "run_s": r3(t1 - 2.5 - t0), "steps": int(STEP[-1]), "finishes": end["finishes"],
                      "final_true": [k for k, v in end["truth"].items() if v],
                      "predicate_changes": [[r3(e["t"] - t0), e["goal"], e["holds"]] for e in of("predicate")]}, ensure_ascii=False, indent=1))
    raise SystemExit

NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc"
f = lambda size, bold=False, mono=False: ImageFont.truetype(NOTO % ("Bold" if bold else "Regular"), size, index=7 if mono else 2)  # noqa: E731
F = {"h": f(24, True), "b": f(22), "bb": f(24, True), "s": f(18), "sb": f(18, True), "m": f(16, mono=True), "cap": f(32, True), "tag": f(26, True)}
stmts = []
for i, e in enumerate(ev):
    if e["kind"] == "stmt":
        done = next((x for x in ev[i + 1 :] if x["kind"] == "stmt_end"), None)
        stmts.append(dict(a=e["t"], b=done["t"] if done else 1e9, cell=e["cell"], code=e["code"].strip("\n"), cut=bool(done and done["preempted"])))
goals = [(t0, scene_ev["language"], "initial task (text)")]
for s in speech:
    goals.append((s["heard"], s["words"], "voice redirect" if s["mode"] == "wav" else "voice follow-up"))
log = []
for s in speech:
    log.append((s["a"], BLUE, "user starts speaking"))
    log.append((s["b"], BLUE, "speech ends, WAV submitted"))
    log.append((s["heard"], AMBER, f"Whisper transcript ready (+{s['heard'] - s['b']:.2f} s)"))
for h in halts:
    log.append((h["t"], RED, f"motion interrupted, step {h['step']} (+{h['t'] - h['cue']['b']:.2f} s)"))
for n in new_motion:
    log.append((n["t"], GREEN, f"first new motion (+{n['t'] - n['cue']['b']:.2f} s)"))
for e in of("finish"):
    log.append((e["t"], GREEN, f"model calls finish({e['arguments'].get('status')})"))
for e in of("predicate"):
    log.append((e["t"], GREEN if e["holds"] else DIM, f"LIBERO: {e['goal'].replace('_', ' ')} = {e['holds']}"))
log.sort(key=lambda x: x[0])
moving = lambda t: (i := bisect.bisect_right(T, t)) > 1 and t - T[i - 1] < 0.12  # noqa: E731

# -- the simulator view ---------------------------------------------------------------------------
scene = LiberoScene(opt("--suite"), int(opt("--task")), int(opt("--seed")))
m, d = scene.model, scene.data
m.vis.map.znear = 0.01
m.vis.global_.offwidth, m.vis.global_.offheight = SW, SH
ren = mujoco.Renderer(m, SH, SW)
cam = mujoco.MjvCamera()  # facing the robot, over the table
cam.lookat[:] = scene.frame.point_libero([-0.02, 0.10, 0.90])
cam.distance, cam.azimuth, cam.elevation = 1.25, 180, -32
vopt = mujoco.MjvOption()
vopt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
vopt.sitegroup[:] = 0
shot = [None, None]


def sim(t):
    i = max(0, bisect.bisect_right(T, t) - 1)
    if shot[0] != i:
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=cam, scene_option=vopt)
        shot[:] = [i, Image.fromarray(ren.render())]
    return shot[1], int(STEP[i])


def wrap(draw, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n" or draw.textlength(cur + ch, font=font) > width:
            cut = cur.rfind(" ")
            if ch not in "\n " and cut > 0:
                lines.append(cur[:cut])
                cur = cur[cut + 1 :] + ch
            else:
                lines.append(cur)
                cur = "" if ch in "\n " else ch
        else:
            cur += ch
    return lines + [cur]


def frame(t):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im, "RGBA")
    pic, step = sim(t)
    im.paste(pic, (0, TOP))
    dr.text((20, 14), f"PyRUA-Duplex · LIBERO simulation (MuJoCo) · model: {a.model_label} · 1x real time", font=F["h"], fill=FG)
    clock = f"{t - t0:6.2f} s   step {step}"
    dr.text((W - 24 - dr.textlength(clock, font=F["h"]), 14), clock, font=F["h"], fill=FG)
    if a.test_label:
        dr.rectangle((0, TOP, SW, TOP + 46), fill=(150, 20, 20, 230))
        dr.text((20, TOP + 5), a.test_label, font=F["tag"], fill=(255, 255, 255))
    # state badge
    cut = next((h for h in halts if h["t"] <= t < h["t"] + 1.6), None)
    talk = next((s for s in speech if s["a"] <= t < s["b"]), None)
    mv = moving(t)
    label, col = ("ARM MOVING", GREEN) if mv else ("ARM STILL · waiting for the model", DIM)
    fins = [e["t"] for e in of("finish") if e["t"] <= t]
    if fins and not mv and not any(fins[-1] < g[0] <= t for g in goals):
        label = "TASK FINISHED · listening"
    if cut:
        label, col = "INTERRUPTED BY VOICE", RED
        dr.rectangle((0, TOP, SW - 1, TOP + SH - 1), outline=RED, width=10)
    y = TOP + (60 if a.test_label else 18)
    w = dr.textlength(label, font=F["tag"])
    dr.rounded_rectangle((20, y, 20 + w + 32, y + 46), 10, fill=(*col, 235))
    dr.text((36, y + 4), label, font=F["tag"], fill=(10, 12, 16))
    # caption with the waveform of what is being said
    s = next((s for s in speech if s["a"] <= t < min(s["heard"], s["b"] + 5) + 4), None)
    if s:
        y = TOP + SH + 6
        dr.rounded_rectangle((6, y, SW - 6, y + 104), 14, fill=PANEL, outline=BLUE, width=2)
        head = "USER SPEAKING" if talk else "VOICE COMMAND" + (" (redirect)" if s["mode"] == "wav" else " (follow-up task)")
        dr.text((30, y + 8), head + "  · synthetic speech", font=F["sb"], fill=BLUE)
        n = 150
        chunk = max(1, len(s["pcm"]) // n)
        amp = np.abs(s["pcm"][: chunk * n]).reshape(n, chunk).max(1)
        frac = (t - s["a"]) / (s["b"] - s["a"])
        for i, v in enumerate(amp):
            x = 700 + i * 3.4
            h = 2 + 16 * float(v / (amp.max() + 1e-6))
            dr.line((x, y + 24 - h, x, y + 24 + h), fill=BLUE if i / n <= frac else (70, 78, 92), width=2)
        txt = s["words"] if t >= s["heard"] else ("..." if talk else "transcribing ...")
        dr.text((30, y + 48), txt, font=F["cap"], fill=FG)
    # right panel: instruction
    X, PW = SW + 20, W - SW - 40
    y = TOP + 6
    dr.text((X, y), "INSTRUCTION", font=F["sb"], fill=DIM)
    y += 30
    known = [g for g in goals if g[0] <= t]
    for i, (_, text, src) in enumerate(known):
        on = i == len(known) - 1
        dr.text((X, y), src, font=F["s"], fill=BLUE if on else DIM)
        y += 26
        for line in wrap(dr, text, F["bb"] if on else F["b"], PW):
            dr.text((X, y), line, font=F["bb"] if on else F["b"], fill=FG if on else DIM)
            if not on and known[i + 1][2] == "voice redirect":
                dr.line((X, y + 17, X + dr.textlength(line, font=F["b"]), y + 17), fill=RED, width=2)
            y += 33
        y += 8
    # code: the statements of the current cell, the running one lit
    y = TOP + 316
    dr.text((X, y), "MODEL CODE (statements as they run)", font=F["sb"], fill=DIM)
    y += 30
    dr.rounded_rectangle((X - 8, y, W - 12, y + 366), 10, fill=PANEL)
    past = [s for s in stmts if s["a"] <= t]
    if past:
        rows = []
        for s in [s for s in past if s["cell"] == past[-1]["cell"]]:
            live = t < s["b"]
            c = FG if live else (RED if s["cut"] else DIM)
            for raw in s["code"].split("\n"):
                for part in textwrap.wrap(raw, 62, subsequent_indent="    ", replace_whitespace=False, drop_whitespace=False) or [""]:
                    rows.append((part, c, live))
            if s["cut"] and not live:
                rows.append(("# <- stopped here by the voice command", RED, False))
        for part, c, live in rows[-16:]:
            y += 22
            if live:
                dr.rectangle((X - 4, y - 12, W - 16, y + 10), fill=(52, 70, 104))
            dr.text((X + 4, y - 13), part, font=F["m"], fill=c)
    # events
    y = TOP + 726
    dr.text((X, y), "EVENTS", font=F["sb"], fill=DIM)
    y += 30
    for tt, c, text in [x for x in log if x[0] <= t][-8:]:
        line = f"{tt - t0:6.2f}  {text}"
        while dr.textlength(line, font=F["s"]) > PW:
            line = line[:-2]
        dr.text((X, y), line, font=F["s"], fill=c)
        y += 25
    # timeline
    y = H - 34
    x_of = lambda q: 20 + (q - t0) / (t1 - t0) * (W - 40)  # noqa: E731
    dr.rectangle((20, y, W - 20, y + 12), fill=PANEL)
    for q in np.arange(t0, min(t, t1), 0.1):
        if moving(q):
            dr.rectangle((x_of(q), y, x_of(q + 0.1), y + 12), fill=(48, 120, 84))
    for s in speech:
        if s["a"] <= t:
            dr.rectangle((x_of(s["a"]), y - 8, x_of(min(t, s["b"])), y - 2), fill=BLUE)
    for h in halts:
        if h["t"] <= t:
            dr.rectangle((x_of(h["t"]) - 2, y - 10, x_of(h["t"]) + 2, y + 16), fill=RED)
    dr.rectangle((x_of(t) - 1, y - 6, x_of(t) + 1, y + 18), fill=FG)
    return im


def end_card(base):
    im = Image.blend(base, Image.new("RGB", (W, H), BG), 0.82)
    dr = ImageDraw.Draw(im)
    y = 180
    rows = [("Final scene, checked with LIBERO's own success predicates", F["cap"], FG)]
    rows += [(f"{k.replace('_', ' ')}: {v}", F["cap"], GREEN if v else DIM) for k, v in end["truth"].items() if v or any(e["goal"] == k for e in of("predicate"))]
    if not any(end["truth"].values()):
        rows.append(("no goal of the suite holds", F["cap"], RED))
    rows.append(("", F["b"], FG))
    for h in halts:
        n = next((n for n in new_motion if n["cue"] is h["cue"]), None)
        rows.append((f"After the redirect was submitted: transcript {h['cue']['heard'] - h['cue']['b']:.2f} s, motion stopped {h['t'] - h['cue']['b']:.2f} s"
                     + (f", first new motion {n['t'] - h['cue']['b']:.2f} s" if n else ""), F["b"], FG))
    rows += [("Speech is synthetic (macOS say), transcribed by Whisper large-v3-turbo. Arm paced at LIBERO's 20 Hz.", F["b"], DIM), (f"Model: {a.model_label}", F["b"], DIM)]
    if a.test_label:
        rows.append((a.test_label, F["cap"], RED))
    for text, font, c in rows:
        dr.text((160, y), text, font=font, fill=c)
        y += font.size + 26
    return im


a.out.parent.mkdir(parents=True, exist_ok=True)
if a.only:
    for q in a.only.split(","):
        frame(t0 + float(q)).save(a.out.with_suffix(f".{q}.png"))
    end_card(frame(t1)).save(a.out.with_suffix(".end.png"))
    raise SystemExit
sr = 48000
audio = np.zeros(int((t1 - t0 + CARD_S) * sr), dtype=np.float32)
for s in speech:
    n = int(len(s["pcm"]) * sr / s["rate"])
    x = np.interp(np.arange(n) / sr, np.arange(len(s["pcm"])) / s["rate"], s["pcm"])
    i = int((s["a"] - t0) * sr)
    audio[i : i + n] += x[: max(0, len(audio) - i)]
wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
with wave.open(wav, "wb") as wf:
    wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(sr)
    wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-i", wav]
    + ["-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest", str(a.out)],
    stdin=subprocess.PIPE,
)
im = None
for i in range(int((t1 - t0) * a.fps)):
    im = frame(t0 + i / a.fps)
    ff.stdin.write(im.tobytes())
card = end_card(im).tobytes()
for _ in range(int(CARD_S * a.fps)):
    ff.stdin.write(card)
ff.stdin.close()
raise SystemExit(ff.wait())
