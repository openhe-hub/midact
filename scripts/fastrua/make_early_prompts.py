"""Save the first request of many LIBERO episodes (system prompt, task card, two camera pictures, tools).

Runs Fast-RUA's own harness up to the point where it would ask the model, so the requests are exactly
what an episode sends.  Used by latency_bench.py.
    python make_early_prompts.py --out DIR --episodes libero_goal_t0:0,libero_goal_t1:0,...
"""
import argparse
import json
import os
from pathlib import Path

from rua_harness.benches.run import make_session, settings_for
from rua_harness.runtime.episode import Episode

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--episodes", required=True)
p.add_argument("--egl", default="1")
a = p.parse_args()
os.environ.setdefault("OPENAI_API_KEY", "local-eval")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for item in a.episodes.split(","):
    task, seed = item.rsplit(":", 1)
    settings = settings_for("libero", task, None, [
        "api_base=http://127.0.0.1:1/v1", "model=fast-rua-qwen27b", "reasoning_effort=", "depth=true",
        "max_turns=60", "budget_s=1800", "images_max=20", "images_low=14", "stream=false"])
    session = make_session("libero", task, int(seed), python=os.environ["RUA_HARNESS_LIBERO_PYTHON"],
                           env_file=os.environ.get("RUA_HARNESS_LIBERO_ENV"), egl=a.egl, profile="libero")
    ep = Episode(session, settings, out / "records")
    try:
        ep._setup()
        body = {"messages": ep.conv.wire(), "tools": ep.tools}
        (out / f"early_{task}_s{seed}.json").write_text(json.dumps(body))
        print(task, seed, "saved", flush=True)
    finally:
        ep.end = "prompt_only"
        ep._wrap_up()
