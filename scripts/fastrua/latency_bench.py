"""Single-stream latency of a served Fast-RUA model on recorded harness requests.

Each JSON file holds one request ({"messages", "tools"}).  With --prime DIR, the file of the same
name there (the request one turn earlier) is sent first, unmeasured, so the measured request finds
the prefix cache as it would in an episode.  Times are from sending the request:
  ttft       first token of any kind
  statement  first complete Python statement (Duplex's own OpenAIToolCallStreamParser), i.e. when
             streaming execution could move the arm
  total      end of the reply
"""
import argparse
import json
import statistics as st
import subprocess
import time
import uuid
from pathlib import Path

import httpx

from pyrualean.skydive.stream_parser import OpenAIToolCallStreamParser, StatementChunk

p = argparse.ArgumentParser()
p.add_argument("--requests", required=True)
p.add_argument("--glob", default="*.json")
p.add_argument("--prime")
p.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
p.add_argument("--model", default="fast-rua-qwen27b")
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--top-p", type=float, default=0.95)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--cold", action="store_true", help="a fresh cache_salt per request: nothing is found in the cache")
p.add_argument("--warmup-last", action="store_true", help="warm up on the last files instead of the first")
p.add_argument("--label", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
client = httpx.Client(trust_env=False, timeout=600)


def ask(body, salt=None):
    body = {**body, "model": a.model, "temperature": a.temperature, "top_p": a.top_p, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if salt:
        body["cache_salt"] = salt
    raw = json.dumps(body).encode()
    parser = OpenAIToolCallStreamParser()
    row = {"ttft": None, "statement": None, "usage": None, "finish": None}
    t0 = time.perf_counter()
    with client.stream("POST", a.url, content=raw, headers={"Content-Type": "application/json"}) as r:
        if r.status_code != 200:
            raise SystemExit(f"HTTP {r.status_code}: {r.read()[:500]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            d = json.loads(line[5:])
            row["usage"] = d.get("usage") or row["usage"]
            for c in d.get("choices") or []:
                row["finish"] = c.get("finish_reason") or row["finish"]
                delta = c.get("delta") or {}
                now = time.perf_counter() - t0
                if row["ttft"] is None and (delta.get("content") or delta.get("tool_calls") or delta.get("reasoning")):
                    row["ttft"] = now
                for ev in parser.feed_chunk(delta):
                    if row["statement"] is None and isinstance(ev, StatementChunk):
                        row["statement"] = now
                        row["first_statement"] = getattr(ev, "source", None) or getattr(ev, "code", None)
    row["total"] = time.perf_counter() - t0
    parser.finalize(finish_reason=row["finish"])
    row["text"] = parser.content_text
    row["code"] = [c.arguments.get("code") for c in parser.tool_calls]
    return row


files = sorted(Path(a.requests).glob(a.glob))
rows = []
if a.warmup_last:
    files = files[len(files) - a.warmup:] + files[: len(files) - a.warmup]
for f in files[:a.warmup]:
    ask(json.loads(f.read_text()))
for f in files[a.warmup:]:
    salt = uuid.uuid4().hex if a.cold or a.prime else None
    if a.prime:  # a salt of its own: only this priming request is in the cache, not an earlier run's
        ask({**json.loads((Path(a.prime) / f.name).read_text()), "max_tokens": 1}, salt)
    body = json.loads(f.read_text())
    row = ask(body, salt)
    row["file"] = f.name
    row["images"] = sum(1 for m in body["messages"] if isinstance(m.get("content"), list)
                        for q in m["content"] if q.get("type") == "image_url")
    rows.append(row)
    print(f.name, {k: round(row[k], 2) if row[k] else row[k] for k in ("ttft", "statement", "total")},
          row["usage"], flush=True)


def q(name):
    v = sorted(r[name] for r in rows if r[name] is not None)
    return {"n": len(v), "median": round(st.median(v), 3), "p90": round(v[min(len(v) - 1, int(0.9 * len(v)))], 3),
            "min": round(v[0], 3), "max": round(v[-1], 3)} if v else None


gen = [r["usage"]["completion_tokens"] for r in rows]
speed = [r["usage"]["completion_tokens"] / max(1e-6, r["total"] - r["ttft"]) for r in rows]
mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True)
summary = {"label": a.label, "cold": a.cold, "requests": len(rows), "temperature": a.temperature,
           "ttft_s": q("ttft"), "first_statement_s": q("statement"), "total_s": q("total"),
           "output_tokens": {"median": st.median(gen), "max": max(gen)}, "decode_tok_per_s_median": round(st.median(speed), 1),
           "prompt_tokens_median": st.median(r["usage"]["prompt_tokens"] for r in rows),
           "images_median": st.median(r["images"] for r in rows), "gpu_mem_used": mem.stdout.split("\n")[:2]}
Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
print(json.dumps(summary, indent=1))
