"""Pick the longest recorded requests of real episodes, and for each the request one turn earlier.
    python pick_long.py GATEWAY_RECORDS OUT_DIR [N]     -> OUT_DIR/long/*.json, OUT_DIR/prime/*.json"""
import hashlib
import json
import sys
from pathlib import Path

src, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 23
eps = {}
for f in sorted(src.glob("*/request.json")):
    res = f.parent / "result.json"
    if not res.exists() or json.loads(res.read_text()).get("status") != "completed":
        continue
    body = json.loads(f.read_text())
    key = hashlib.sha256(json.dumps(body["messages"][1]).encode()).hexdigest()[:8]  # the task card with its pictures
    usage = json.loads(res.read_text())["usage"]
    images = sum(1 for m in body["messages"] if isinstance(m.get("content"), list) for q in m["content"] if q.get("type") == "image_url")
    eps.setdefault(key, []).append((usage["prompt_tokens"], images, {"messages": body["messages"], "tools": body["tools"]}))
rows = [(t, im, key, i) for key, turns in eps.items() for i, (t, im, _) in enumerate(turns) if i > 0]
rows.sort(reverse=True)
for d in ("long", "prime"):
    (out / d).mkdir(parents=True, exist_ok=True)
for rank, (t, im, key, i) in enumerate(rows[:n]):
    (out / "long" / f"{rank:02d}_{key}_{i}.json").write_text(json.dumps(eps[key][i][2]))
    (out / "prime" / f"{rank:02d}_{key}_{i}.json").write_text(json.dumps(eps[key][i - 1][2]))
    print(rank, key, "turn", i + 1, "tokens", t, "images", im)
