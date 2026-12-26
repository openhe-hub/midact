"""TEST ONLY: streams fixed replies in OpenAI SSE format, to try the adapter without a model (dry_run.sh)."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CELLS = ["s = robot.state()\nprint(s)\nx = 3\n\ndef f(v):\n    return v * 2\n\nrobot.goto(by=(0.10, 0, 0))\nprint('one', f(x))\nrobot.goto(by=(-0.10, 0.15, 0))\nprint('never if interrupted')\nf(21)\n",
         "print(x)\nrobot.goto(by=(0, -0.05, 0))\n1/0\nprint('no')\n", "x + 1\n", "robot.wait(5)\nrobot.look()\n'end'"]
n = [0]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        json.dump([m if not isinstance(m.get("content"), list) else {**m, "content": [q if q["type"] == "text" else "IMG" for q in m["content"]]} for m in body["messages"]][1:], open(sys.argv[1], "w"), indent=1)
        i = n[0]; n[0] += 1
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def send(delta, fin=None, **kw):
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": fin}], **kw}) + "\n\n").encode()); self.wfile.flush()
        try:
            time.sleep(0.3); send({"content": "I look and move."})
            if i < len(CELLS):
                args, name = json.dumps({"code": CELLS[i]}), "python"
            else:
                args, name = json.dumps({"status": "stuck", "summary": "test"}), "finish"
            send({"tool_calls": [{"index": 0, "id": f"c{i}", "function": {"name": name, "arguments": ""}}]})
            for k in range(0, len(args), 6):
                time.sleep(0.03); send({"tool_calls": [{"index": 0, "function": {"arguments": args[k:k+6]}}]})
            send({}, "tool_calls", usage={"prompt_tokens": 1, "completion_tokens": 1})
        except BrokenPipeError:
            print("client went away in reply", i, flush=True)
ThreadingHTTPServer(("127.0.0.1", 18999), H).serve_forever()
