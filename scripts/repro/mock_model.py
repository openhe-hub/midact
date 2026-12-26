"""TEST ONLY: a scripted stand-in for the model, speaking streaming Chat Completions with tool calls.

It does not understand anything: it plays fixed Python cells and picks the next one by looking for the
markers the runtime puts in a redirect / a follow-up task.  Used to test the recorder, never for results.
    python mock_model.py --port 18460
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PICK = '''import numpy as np
b = robo.locate('the black bowl')
t = robo.locate('the round stove burner')
r = b.width_m / 2 - 0.004
g = [b.center_xyz[0] + r, b.center_xyz[1], b.top_z - 0.025]
robo.move_to([g[0], g[1], b.top_z + 0.08], arm='right', gripper=robo.OPEN, pitch=90, yaw=0)
robo.move_to(g, arm='right', gripper=robo.OPEN, pitch=90, yaw=0)
print(robo.set_gripper('right', robo.CLOSE))
robo.move_to([g[0], g[1], g[2] + 0.16], arm='right', gripper=robo.CLOSE)
robo.move_to([t.center_xyz[0] + r, t.center_xyz[1], g[2] + 0.16], arm='right', gripper=robo.CLOSE)
robo.move_to([t.center_xyz[0] + r, t.center_xyz[1], t.top_z + 0.04], arm='right', gripper=robo.CLOSE)
robo.set_gripper('right', robo.OPEN)
robo.show('cam_head')
'''
REDIRECT = '''p = robo.locate('the white plate with red rings')
robo.move_to([p.center_xyz[0] + r, p.center_xyz[1], g[2] + 0.12], arm='right', gripper=robo.CLOSE)
robo.move_to([p.center_xyz[0] + r, p.center_xyz[1], g[2] + 0.02], arm='right', gripper=robo.CLOSE)
robo.set_gripper('right', robo.OPEN)
robo.move_to([p.center_xyz[0] + r, p.center_xyz[1], g[2] + 0.16], arm='right', gripper=robo.OPEN)
robo.show('cam_head')
'''
NEXT = '''c = robo.locate('the blue cream cheese box'); print('CHEESE', c.center_xyz, c.top_z, c.confidence if hasattr(c,'confidence') else '')
b = robo.locate('the black bowl')
robo.move_to([c.center_xyz[0], c.center_xyz[1], c.top_z + 0.10], arm='right', gripper=robo.OPEN, pitch=90, yaw=c.grasp_yaw)
robo.move_to([c.center_xyz[0], c.center_xyz[1], c.center_xyz[2] - 0.004], arm='right', gripper=robo.OPEN)
print(robo.set_gripper('right', robo.CLOSE))
robo.move_to([c.center_xyz[0], c.center_xyz[1], c.top_z + 0.17], arm='right', gripper=robo.CLOSE)
robo.move_to([b.center_xyz[0], b.center_xyz[1], b.top_z + 0.12], arm='right', gripper=robo.CLOSE)
robo.move_to([b.center_xyz[0], b.center_xyz[1], b.top_z + 0.03], arm='right', gripper=robo.CLOSE)
robo.set_gripper('right', robo.OPEN)
robo.move_to([b.center_xyz[0], b.center_xyz[1], b.top_z + 0.15], arm='right', gripper=robo.OPEN)
robo.show('cam_head')
'''


# --fixed: object positions of libero_goal / seed 40 typed in, for tests while no SAM3 service runs
FIXED = '''from types import SimpleNamespace as NS
_P = {'the black bowl': (0.008, 0.12, 0.82, 0.10), 'the round stove burner': (-0.214, -0.054, 0.80, 0.10),
      'the white plate with red rings': (0.029, 0.261, 0.785, 0.15), 'the blue cream cheese box': (-0.111, 0.176, 0.785, 0.04)}
def _locate(n):
    x, y, z, w = _P[n]
    return NS(center_xyz=(x, y, z - 0.02), top_z=z, width_m=w, grasp_yaw=0)
'''


HELD = "h = 0.01 < robo.state().right.gripper < 0.9\n"
CHEESE = HELD + NEXT.replace("c = robo", "if not h: c = robo", 1).replace("\nrobo.move_to([c.", "\nif not h: robo.move_to([c.").replace("\nprint(robo.set_gripper('right', robo.CLOSE))", "\nif not h: robo.set_gripper('right', robo.CLOSE)")
WINE = HELD + '''if not h: w = robo.locate('the wine bottle')
k = robo.locate('the dark wooden cabinet')
if not h: robo.move_to([w.center_xyz[0], w.center_xyz[1], w.top_z + 0.06], arm='right', gripper=robo.OPEN, pitch=90, yaw=0)
if not h: robo.move_to([w.center_xyz[0], w.center_xyz[1], w.top_z - 0.03], arm='right', gripper=robo.OPEN)
if not h: robo.set_gripper('right', robo.CLOSE)
robo.move_to([w.center_xyz[0], w.center_xyz[1], k.top_z + 0.27], arm='right', gripper=robo.CLOSE)
robo.move_to([k.center_xyz[0], k.center_xyz[1], k.top_z + 0.27], arm='right', gripper=robo.CLOSE)
robo.move_to([k.center_xyz[0], k.center_xyz[1], k.top_z + w.height_m - 0.02], arm='right', gripper=robo.CLOSE)
robo.set_gripper('right', robo.OPEN)
robo.move_to([k.center_xyz[0], k.center_xyz[1], k.top_z + 0.3], arm='right', gripper=robo.OPEN)
robo.show('cam_head')
'''


# RoboDojo stack_blocks, layout 0
RD = ['''w = robo.locate('the wooden cube')
print(w.center_xyz)
robo.move_to([-0.243, -0.055, 0.87], arm='left', gripper=robo.OPEN, pitch=90, yaw=0)
robo.move_to([-0.243, -0.055, 0.782], arm='left', gripper=robo.OPEN)
print(robo.set_gripper('left', robo.CLOSE))
robo.move_to([-0.243, -0.055, 0.88], arm='left', gripper=robo.CLOSE)
for _ in range(2):
    robo.move_to([-0.1, -0.15, 0.88], arm='left', gripper=robo.CLOSE)
    robo.move_to([-0.3, 0.0, 0.88], arm='left', gripper=robo.CLOSE)
robo.move_to([0.0, -0.2, 0.88], arm='left', gripper=robo.CLOSE)
robo.move_to([0.0, -0.2, 0.783], arm='left', gripper=robo.CLOSE)
robo.set_gripper('left', robo.OPEN)
robo.move_to([0.0, -0.2, 0.88], arm='left', gripper=robo.OPEN)
''', '''robo.move_to([-0.1, 0.0, 0.88], arm='left', gripper=robo.CLOSE)
robo.move_to([-0.1, 0.0, 0.783], arm='left', gripper=robo.CLOSE)
robo.set_gripper('left', robo.OPEN)
robo.home('left')
robo.show('cam_head')
''']


def text_of(msg) -> str:
    c = msg.get("content") or ""
    return c if isinstance(c, str) else "\n".join(p.get("text", "") for p in c if isinstance(p, dict))


def choose(messages) -> tuple[str, dict]:
    tail = []
    for m in reversed(messages):
        if m["role"] == "assistant":
            break
        tail.append(text_of(m))
    last = "\n".join(tail)
    if OPTS.rd:
        seen = "\n".join(text_of(m) for m in messages[1:])
        hit = "on top" in seen and "MOCKED" not in json.dumps(messages[1:])
        return ("python", {"code": RD[0]}) if len(messages) == 1 else ("python", {"code": "# MOCKED\n" + RD[1]}) if hit else ("finish", {"status": "success", "summary": "MOCK"})
    if OPTS.program:  # RoboDojo: a fixed program from PyRUA_RSI, once
        return ("python", {"code": open(OPTS.program).read()}) if len(messages) == 1 else ("finish", {"status": "success", "summary": "MOCK"})
    if len(messages) == 1:
        return "python", {"code": PICK}
    every = "\n".join(text_of(m) for m in messages[1:] if m["role"] != "assistant")
    stage = WINE if "wine" in every else CHEESE if "奶酪" in every else REDIRECT if "the plate" in every else PICK
    if any(k in last for k in ("next_instruction", "steering_update", "live_interrupt", '"preempted"', "Error")):
        return "python", {"code": stage}
    return "finish", {"status": "success", "summary": "MOCK"}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name, args = choose(body["messages"])
        if OPTS.fixed and "code" in args:
            args = {"code": FIXED + args["code"].replace("robo.locate", "_locate")}
            if "cream" in args["code"].split(FIXED)[1]:
                args["code"] = args["code"].replace("_locate('the black bowl')", "NS(center_xyz=(p.center_xyz[0], p.center_xyz[1], 0), top_z=0.83)")
        print("request", len(body["messages"]), "messages ->", name, flush=True)
        if not body.get("stream"):
            time.sleep(4)
            msg = {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{time.time()}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
            raw = json.dumps({"id": "mock", "object": "chat.completion", "model": "MOCK", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        rid = f"mock-{time.time()}"

        def send(delta, fin=None, usage=None):
            d = {"id": rid, "object": "chat.completion.chunk", "model": "MOCK", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if usage:
                d["usage"] = usage
            self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            self.wfile.flush()

        try:
            time.sleep(1.0)
            send({"role": "assistant", "tool_calls": [{"index": 0, "id": rid, "type": "function", "function": {"name": name, "arguments": ""}}]})
            raw = json.dumps(args)
            for i in range(0, len(raw), 6):
                send({"tool_calls": [{"index": 0, "function": {"arguments": raw[i : i + 6]}}]})
                time.sleep(0.02)
            send({}, "tool_calls", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            print("client aborted the stream", flush=True)
        self.close_connection = True


p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=18460)
p.add_argument("--fixed", action="store_true")
p.add_argument("--program")
p.add_argument("--rd", action="store_true")
OPTS = p.parse_args()
ThreadingHTTPServer(("127.0.0.1", OPTS.port), H).serve_forever()
