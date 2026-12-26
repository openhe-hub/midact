"""Print one run as text: statements, interruptions, results, latencies.   show_run.py RUN_DIR"""
import json, sys
from pathlib import Path
R = Path(sys.argv[1]); ev = [json.loads(l) for f in ("timeline.jsonl", "sim_events.jsonl") for l in open(R / f)]
ev.sort(key=lambda e: e["t"]); t0 = next(e["t"] for e in ev if e["kind"] == "agent_start")
for e in ev:
    k = e["kind"]
    if k in ("meta", "scene", "call", "call_end") or (k == "stmt_end" and not e["error"]): continue
    if k == "reply":
        s = e["sent"]; e = {q: round(e[q] - s, 2) for q in ("first_token", "first_statement", "last_token") if e.get(q)} | {"text": e["text"][:200], "cut": e["cancelled"], "usage": (e.get("usage") or {}).get("completion_tokens")} | {"t": e["t"]}
    print(f"{e['t']-t0:7.2f} {k:12s}", str({q: v for q, v in e.items() if q not in ("t", "kind", "truth", "wav")})[:420])
