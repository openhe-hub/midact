"""Render a fastrua.play recording to MP4: simulator view, speech on the audio track, live captions.

Video time is the run's wall-clock time (1x), one take from the first request to the last result; the
frames are drawn afterwards from the recorded qpos.  Run in Fast-RUA's LIBERO environment.
    python render_demo.py RUN_DIR OUT.mp4 [--metrics] [--only 3,12.5] [--fps 25] [--attempts TEXT]
"""
import argparse
import bisect
import json
import os
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--model-label", default="Fast-RUA-27B-RL (Qwen3.8-27B)")
p.add_argument("--server-label", default="vLLM + DFlash2, 2x L40S")
p.add_argument("--attempts", default="")
p.add_argument("--fps", type=int, default=25)
p.add_argument("--crf", default="20")
p.add_argument("--only", default="")
p.add_argument("--metrics", action="store_true")
a = p.parse_args()

ev = [json.loads(x) for x in open(a.run / "timeline.jsonl", encoding="utf-8")]
ev += [json.loads(x) for x in open(a.run / "sim_events.jsonl", encoding="utf-8")]
ev.sort(key=lambda e: e["t"])
z = np.load(a.run / "states.npz")
T, Q, STEP = z["t"], z["qpos"], z["step"]
of = lambda *k: [e for e in ev if e["kind"] in k]  # noqa: E731
first = lambda items, t: next((e for e in items if e["t"] >= t), None)  # noqa: E731
meta, scene_ev = of("meta")[0], of("scene")[0]
truth = [e for e in of("end") if "truth" in e][-1]["truth"]
t0 = of("agent_start")[0]["t"]
t1 = (of("done")[-1]["t"] if of("done") else of("end")[-1]["t"]) + 2.5
CARD_S = 6.0
moving = lambda t: (i := bisect.bisect_right(T, t)) > 1 and t - T[i - 1] < 0.12  # noqa: E731

speech = []
for e in of("speech_start"):
    sub = next((x for x in of("speech_end") if x["cue"] == e["cue"]), None)
    if sub is None:
        continue
    with wave.open(e["wav"]) as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        rate = wf.getframerate()
    ins = first(of("instruction"), sub["t"])
    heard = first(of("transcript"), sub["t"]) if e["mode"] == "redirect" else ins
    s = dict(a=e["t"], b=sub["t"], mode=e["mode"], pcm=pcm, rate=rate, moving=moving(sub["t"]),
             heard=heard["t"] if heard else 1e12, words=ins["text"] if ins else "", ins=ins["t"] if ins else 1e12)
    stop, rest = first(of("stop_seen"), sub["t"]), first(of("braked"), sub["t"])
    s["stop"] = stop if stop and stop["t"] < s["ins"] else None
    s["rest"] = rest if rest and rest["t"] < s["ins"] else None
    i = bisect.bisect_right(T, s["ins"])
    s["new"] = float(T[i]) if i < len(T) else None
    done = first(of("done"), s["ins"])
    s["done"] = done
    speech.append(s)
if a.metrics:
    r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
    out = [{"mode": s["mode"], "transcript": s["words"], "speech_s": [r3(s["a"] - t0), r3(s["b"] - t0)],
            "arm_moving_when_speech_ended": bool(s["moving"]),
            "speech_end_to_transcript_s": r3(s["heard"] - s["b"]),
            "speech_end_to_motion_cut_s": r3(s["stop"]["t"] - s["b"]) if s["stop"] else None,
            "speech_end_to_arm_at_rest_s": r3(s["rest"]["t"] - s["b"]) if s["rest"] else None,
            "speech_end_to_first_new_motion_s": r3(s["new"] - s["b"]) if s["new"] else None,
            "speech_end_to_done_s": r3(s["done"]["t"] - s["b"]) if s["done"] else None,
            "success": bool(s["done"] and s["done"]["success"])} for s in speech]
    print(json.dumps({"cues": out, "run_s": r3(t1 - 2.5 - t0), "steps": int(STEP[-1]), "done": of("done"),
                      "final_true": [k for k, v in truth.items() if v],
                      "predicates": [[r3(e["t"] - t0), e["goal"], e["holds"]] for e in of("predicate")]}, indent=1))
    raise SystemExit

import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rua_harness.benches.libero.sim import LiberoSim  # noqa: E402

W, H, SW, SH, TOP = 1920, 1080, 1280, 848, 60
BG, PANEL, FG, DIM = (17, 20, 26), (27, 31, 40), (232, 236, 242), (134, 143, 158)
BLUE, RED, GREEN, AMBER = (96, 165, 250), (248, 97, 97), (74, 210, 140), (247, 190, 80)
D = "/usr/share/fonts/truetype/dejavu/"
f = lambda size, bold=False, mono=False: ImageFont.truetype(D + ("DejaVuSansMono.ttf" if mono else "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)  # noqa: E731
F = {"h": f(21, True), "b": f(20), "bb": f(22, True), "s": f(16), "sb": f(16, True), "m": f(14, mono=True), "cap": f(29, True), "tag": f(24, True), "e": f(25)}
stmts = []
for i, e in enumerate(ev):
    if e["kind"] == "stmt":
        done = next((x for x in ev[i + 1:] if x["kind"] == "stmt_end"), None)
        stmts.append(dict(a=e["t"], b=done["t"] if done else 1e12, cell=e["cell"], code=e["code"],
                          cut=bool(done and (done["error"] or "").startswith("Interrupted"))))
nice = lambda k: k.replace("_", " ")  # noqa: E731
goals = [(t0, scene_ev["language"], "first task (typed)")]
log = []
for s in speech:
    goals.append((s["ins"], s["words"], "voice redirect" if s["mode"] == "redirect" else "voice follow-up"))
    log += [(s["a"], BLUE, "user starts speaking"), (s["b"], BLUE, "speech ends")]
    log.append((s["heard"], AMBER, f"Whisper transcript ready (+{s['heard'] - s['b']:.2f} s)"))
    if s["rest"]:
        log.append((s["rest"]["t"], RED, f"arm stopped, step {s['rest']['step']} (+{s['rest']['t'] - s['b']:.2f} s)"))
    if s["new"]:
        log.append((s["new"], GREEN, f"first new motion (+{s['new'] - s['b']:.2f} s)"))
for e in of("predicate"):
    log.append((e["t"], GREEN if e["holds"] else DIM, f"LIBERO: {nice(e['goal'])} = {e['holds']}"))
for e in of("done"):
    log.append((e["t"], GREEN if e["success"] else RED, "instruction done, gripper open" if e["success"] else "step budget used up"))
log.sort(key=lambda x: x[0])

args = meta["args"]
sim = LiberoSim(args["task"])
sim.reset(args["seed"])
m, d = sim.model, sim.data
m.vis.map.znear = 0.01
m.vis.global_.offwidth, m.vis.global_.offheight = SW, SH
ren = mujoco.Renderer(m, SH, SW)
cam = mujoco.MjvCamera()  # facing the robot, over the table
cam.lookat[:] = [-0.06, 0.02, 0.95]
cam.distance, cam.azimuth, cam.elevation = 1.18, 180, -32
vopt = mujoco.MjvOption()
vopt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
vopt.sitegroup[:] = 0
shot = [None, None]


def view(t):
    i = max(0, bisect.bisect_right(T, t) - 1)
    if shot[0] != i:
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=cam, scene_option=vopt)
        shot[:] = [i, Image.fromarray(ren.render())]
    return shot[1], int(STEP[i])


def wrap(dr, text, font, width):
    lines, cur = [], ""
    for word in text.split():
        if cur and dr.textlength(cur + " " + word, font=font) > width:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    return lines + [cur]


def frame(t):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im, "RGBA")
    pic, step = view(t)
    im.paste(pic, (0, TOP))
    dr.text((20, 17), f"PyRUA-Duplex on open weights  ·  {a.model_label}  ·  {a.server_label}  ·  LIBERO (MuJoCo)  ·  1x speed", font=F["h"], fill=FG)
    clock = f"{t - t0:6.2f} s   step {step}"
    dr.text((W - 24 - dr.textlength(clock, font=F["h"]), 17), clock, font=F["h"], fill=FG)
    talk = next((s for s in speech if s["a"] <= t < s["b"]), None)
    mv, over = moving(t), [e for e in of("done") if e["t"] <= t]
    label, col = ("ARM MOVING", GREEN) if mv else ("ARM STILL · model is thinking, simulation paused", DIM)
    if over and not mv and not any(over[-1]["t"] < g[0] <= t for g in goals):
        label = "DONE · listening" if over[-1]["success"] else "NOT DONE · step budget used up"
    if any(s["rest"] and s["rest"]["t"] <= t < s["rest"]["t"] + 1.6 for s in speech):
        label, col = "INTERRUPTED BY VOICE", RED
        dr.rectangle((0, TOP, SW - 1, TOP + SH - 1), outline=RED, width=10)
    w = dr.textlength(label, font=F["tag"])
    dr.rounded_rectangle((20, TOP + 18, 52 + w, TOP + 62), 10, fill=(*col, 235))
    dr.text((36, TOP + 25), label, font=F["tag"], fill=(10, 12, 16))
    s = next((s for s in speech if s["a"] <= t < min(s["heard"], s["b"] + 5) + 4), None)
    if s:
        y = TOP + SH + 6
        dr.rounded_rectangle((6, y, SW - 6, y + 104), 14, fill=PANEL, outline=BLUE, width=2)
        head = "USER SPEAKING" if talk else "VOICE COMMAND" + (" (redirect)" if s["mode"] == "redirect" else " (follow-up task)")
        dr.text((30, y + 10), head + "  ·  synthetic speech", font=F["sb"], fill=BLUE)
        n = 150
        chunk = max(1, len(s["pcm"]) // n)
        amp = np.abs(s["pcm"][: chunk * n]).reshape(n, chunk).max(1)
        frac = (t - s["a"]) / (s["b"] - s["a"])
        for i, v in enumerate(amp):
            x, h = 700 + i * 3.4, 2 + 16 * float(v / (amp.max() + 1e-6))
            dr.line((x, y + 24 - h, x, y + 24 + h), fill=BLUE if i / n <= frac else (70, 78, 92), width=2)
        dr.text((30, y + 50), f"“{s['words']}”" if t >= s["heard"] else ("..." if talk else "transcribing ..."), font=F["cap"], fill=FG)
    X, PW = SW + 20, W - SW - 40
    y = TOP + 6
    dr.text((X, y), "INSTRUCTION", font=F["sb"], fill=DIM)
    y += 28
    known = [g for g in goals if g[0] <= t]
    for i, (_, text, src) in enumerate(known):
        on = i == len(known) - 1
        dr.text((X, y), src, font=F["s"], fill=BLUE if on else DIM)
        y += 24
        for line in wrap(dr, text, F["bb"] if on else F["b"], PW):
            dr.text((X, y), line, font=F["bb"] if on else F["b"], fill=FG if on else DIM)
            if not on and known[i + 1][2] == "voice redirect":
                dr.line((X, y + 13, X + dr.textlength(line, font=F["b"]), y + 13), fill=RED, width=2)
            y += 31
        y += 8
    y = TOP + 300
    dr.text((X, y), "MODEL CODE (statements as they run)", font=F["sb"], fill=DIM)
    y += 28
    dr.rounded_rectangle((X - 8, y, W - 12, y + 384), 10, fill=PANEL)
    past = [s for s in stmts if s["a"] <= t]
    if past:
        rows = []
        for q in [q for q in past if q["cell"] == past[-1]["cell"]]:
            live = t < q["b"]
            c = FG if live else (RED if q["cut"] else DIM)
            for raw in q["code"].split("\n"):
                for part in textwrap.wrap(raw, 68, subsequent_indent="    ", replace_whitespace=False, drop_whitespace=False) or [""]:
                    rows.append((part, c, live))
            if q["cut"] and not live:
                rows.append(("# <- stopped here by the voice command", RED, False))
        for part, c, live in rows[-18:]:
            y += 20
            if live:
                dr.rectangle((X - 4, y - 10, W - 16, y + 9), fill=(52, 70, 104))
            dr.text((X + 4, y - 9), part, font=F["m"], fill=c)
    y = TOP + 728
    dr.text((X, y), "EVENTS", font=F["sb"], fill=DIM)
    y += 28
    for tt, c, text in [x for x in log if x[0] <= t][-8:]:
        line = f"{tt - t0:6.2f}  {text}"
        while dr.textlength(line, font=F["s"]) > PW:
            line = line[:-2]
        dr.text((X, y), line, font=F["s"], fill=c)
        y += 25
    y = H - 34
    x_of = lambda q: 20 + (q - t0) / (t1 - t0) * (W - 40)  # noqa: E731
    dr.rectangle((20, y, W - 20, y + 12), fill=PANEL)
    for q in np.arange(t0, min(t, t1), 0.1):
        if moving(q):
            dr.rectangle((x_of(q), y, x_of(q + 0.1), y + 12), fill=(48, 120, 84))
    for s in speech:
        if s["a"] <= t:
            dr.rectangle((x_of(s["a"]), y - 8, x_of(min(t, s["b"])), y - 2), fill=BLUE)
        if s["rest"] and s["rest"]["t"] <= t:
            dr.rectangle((x_of(s["rest"]["t"]) - 2, y - 10, x_of(s["rest"]["t"]) + 2, y + 16), fill=RED)
    dr.rectangle((x_of(t) - 1, y - 6, x_of(t) + 1, y + 18), fill=FG)
    return im


def end_card(base):
    im = Image.blend(base, Image.new("RGB", (W, H), BG), 0.86)
    dr = ImageDraw.Draw(im)
    rows = [("Result, judged by LIBERO's own success predicates", F["cap"], FG)]
    done = of("done")
    for i, (_, text, src) in enumerate(goals):
        if i + 1 < len(goals) and goals[i + 1][2] == "voice redirect":
            rows.append((f"“{text}”:  replaced by voice before it was done", F["e"], DIM))
            continue
        r = next((x for x in done if x["t"] >= goals[i][0]), None)
        rows.append((f"“{text}”:  " + ("done" if r and r["success"] else "NOT done"), F["e"], GREEN if r and r["success"] else RED))
    rows.append(("At the end true: " + (", ".join(nice(k) for k, v in truth.items() if v) or "none"), F["b"], FG))
    rows.append(("", F["b"], FG))
    for s in speech:
        bits = [f"transcript {s['heard'] - s['b']:.2f} s"] if s["mode"] == "redirect" else []
        bits += [f"arm stopped {s['rest']['t'] - s['b']:.2f} s"] if s["rest"] else []
        bits += [f"first new motion {s['new'] - s['b']:.2f} s"] if s["new"] else []
        rows.append((("Redirect" if s["mode"] == "redirect" else "Follow-up") + ", after the end of speech:  " + ",  ".join(bits), F["b"], FG))
    rows += [("", F["b"], FG),
             (f"Model: {a.model_label}, open weights, served locally ({a.server_label}). Every motion comes from its code.", F["b"], DIM),
             ("One uncut take at 1x. The simulation stands still while the model thinks; the arm runs at LIBERO's 20 Hz.", F["b"], DIM),
             ("Speech is synthetic (macOS), triggered by a script, transcribed live by Whisper large-v3-turbo.", F["b"], DIM)]
    if a.attempts:
        rows.append((a.attempts, F["b"], DIM))
    y = 150
    for text, font, c in rows:
        dr.text((130, y), text, font=font, fill=c)
        y += font.size + 24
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
    audio[i: i + n] += x[: max(0, len(audio) - i)]
wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
with wave.open(wav, "wb") as wf:
    wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(sr)
    wf.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
ff = subprocess.Popen(
    [os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-i", wav]
    + ["-c:v", "libx264", "-preset", "medium", "-crf", a.crf, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest", str(a.out)],
    stdin=subprocess.PIPE)
im = None
for i in range(int((t1 - t0) * a.fps)):
    im = frame(t0 + i / a.fps)
    ff.stdin.write(im.tobytes())
card = end_card(im).tobytes()
for _ in range(int(CARD_S * a.fps)):
    ff.stdin.write(card)
ff.stdin.close()
raise SystemExit(ff.wait())
