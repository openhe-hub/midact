"""Give a RoboDojo run the files compose.py reads, and check the stack.   prep.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1]); v = run / "voice"
ev = [json.loads(x) for x in open(v / "timeline.jsonl")]
d = np.load(v / "sim.npz"); verdict = json.loads((v / "verdict.json").read_text())
cues = [json.loads(f.read_text()) for f in sorted(v.glob("cue_*.json"))]
NAME = {"block_12_3": "black", "block_15_2": "wood", "block_18_1": "white"}
z = sorted((float(d["obj_" + k][-1][2]), n, d["obj_" + k][-1][:2]) for k, n in NAME.items()); order = [n for _, n, _ in z]
gaps = [round(z[i + 1][0] - z[i][0], 4) for i in range(2)]; off = [round(float(np.abs(z[i + 1][2] - z[i][2]).max()), 4) for i in range(2)]
stacked = all(abs(g - .035) < .004 for g in gaps) and max(off) < .0175  # RoboDojo's limits for blocks of this size
truth = {"native": bool(verdict["success"]), "asked_on_top": bool(cues) and stacked and order[-1] == NAME[cues[0]["block"]]}
ev[0]["args"]["dojo"] = True
ev = [ev[0]] + sorted(ev[1:], key=lambda e: e["t"])
(run / "timeline.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
(run / "sim_events.jsonl").write_text(json.dumps({"t": ev[-1]["t"], "kind": "end", "truth": truth}) + "\n")
np.savez(run / "states.npz", t=d["vt"], step=d["step"])
move = np.diff(d["wall"])[np.diff(d["vt"]) < .05]
print(json.dumps({"run": run.name, "end": ev[-1].get("end"), "turns": ev[-1].get("turns"), "steps": verdict.get("step"), "bottom_to_top": order, "z_gaps": gaps, "xy_off": off, **truth,
                  "progress": verdict.get("progress"), "cues": [(round(c["vt"], 1), NAME[c["block"]]) for c in cues], "sim_speed": round(.04 / float(np.median(move)), 2) if len(move) else None}))
