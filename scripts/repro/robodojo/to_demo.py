"""Give a RoboDojo run the files compose_demo.py reads (rec/timeline.jsonl, rec/states.npz) and check the stack.
    python to_demo.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
rec = run / "rec"
rec.mkdir(exist_ok=True)
ev = [json.loads(x) for x in open(run / "voice/timeline.jsonl")]
d = np.load(run / "voice/sim.npz")
verdict = json.loads((run / "voice/verdict.json").read_text())
cues = {c["i"]: c for c in (json.loads(f.read_text()) for f in run.glob("voice/cue_*.json"))}
NAME = {"block_12_3": "black", "block_15_2": "wood", "block_18_1": "white"}
z = sorted((d["obj_" + k][-1][2], v, d["obj_" + k][-1][:2]) for k, v in NAME.items())
order = [v for _, v, _ in z]
gaps = [round(float(z[i + 1][0] - z[i][0]), 4) for i in range(2)]
off = [round(float(np.abs(z[i + 1][2] - z[i][2]).max()), 4) for i in range(2)]
stacked = all(abs(g - 0.035) < 0.004 for g in gaps) and max(off) < 0.0175  # RoboDojo's xy limit for this block size
truth = {"native": bool(verdict["success"]), "asked_on_top": stacked and order[-1] == NAME[cues[0]["block"]]}
out = [{"t": 0, "kind": "scene", "language": "Stack the three blocks with different textures."}]
for e in ev:
    k = {kk: v for kk, v in e.items() if kk not in ("ev", "vt", "wall")}
    if e["ev"] == "finish":
        k["truth"] = truth
    out.append({"t": e["vt"], "kind": e["ev"], **k})
for c in cues.values():
    out.append({"t": c["vt"], "kind": "speech_start", "cue": c["i"], "wav": c["wav"], "dur": c["dur"]})
out.sort(key=lambda e: e["t"])
(rec / "timeline.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in out))
np.savez(rec / "states.npz", t=d["vt"], step=d["step"])
sub = [e for e in ev if e["ev"] == "speech_submit"][0]
halt = [e for e in ev if e["ev"] == "halt"][0]
new = float(d["vt"][np.searchsorted(d["vt"], halt["vt"] + 0.06)])
moving = np.diff(d["wall"])[np.diff(d["vt"]) < 0.05]
print(json.dumps({"run": run.name, "first_lifted": NAME[cues[0]["block"]], "bottom_to_top": order, "z_gaps": gaps, "xy_offsets": off, **truth,
                  "steps": verdict["step"], "steps_after_sentence": halt["step"] - sub["step"], "halt_s": round(halt["vt"] - sub["vt"], 2),
                  "first_new_motion_s": round(new - sub["vt"], 2), "sentence_to_finish_s": round(ev[-1]["vt"] - sub["vt"], 1),
                  "sim_speed_while_moving": round(0.04 / float(np.median(moving)), 2)}))
