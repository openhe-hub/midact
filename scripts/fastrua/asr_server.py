"""Whisper large-v3-turbo (faster-whisper) behind the two HTTP routes Duplex's voice clients use.

POST /v1/audio/transcriptions (multipart, field "file") and POST /v1/classify_wav ({"wav_path"}), on
127.0.0.1.  The intent is Whisper plus word lists, as in scripts/repro/asr_server.py: the repository
names a spoken-intent classifier but ships none.
"""
import argparse
import email
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from faster_whisper import WhisperModel

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--port", type=int, default=18456)
p.add_argument("--gpu", type=int, default=1)
a = p.parse_args()
model = WhisperModel(a.model_dir, device="cuda", device_index=a.gpu, compute_type="float16")
lock = threading.Lock()
HALT = {"stop", "stop stop", "stop now", "halt", "freeze"}
CHEER = re.compile(r"\b(good|nice|great|perfect|keep going|go on|go ahead|carry on|continue)\b", re.I)
ORDER = re.compile(r"\b(put|place|pick|open|close|turn|move|instead|don.t|not|no)\b", re.I)


def transcribe(audio):
    t0 = time.perf_counter()
    with lock:
        segments, _ = model.transcribe(audio, language="en", beam_size=1, without_timestamps=True)
        text = " ".join(s.text.strip() for s in segments).strip()
    return text, round((time.perf_counter() - t0) * 1000, 1)


def intent_of(text):
    plain = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).lower().strip()
    if plain in HALT:
        return "STOP"
    if not plain:
        return "NOISE"
    return "CONTINUE_OK" if CHEER.search(plain) and not ORDER.search(plain) else "INTERRUPT_REDIRECT"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply(200, {"ok": True})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/v1/classify_wav":
            text, ms = transcribe(json.loads(raw)["wav_path"])
            return self.reply(200, {"intent": intent_of(text), "confidence": 1.0, "latency_ms": ms, "transcript": text})
        msg = email.message_from_bytes(b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + raw)
        audio = next(q.get_payload(decode=True) for q in msg.get_payload() if q.get_param("name", header="content-disposition") == "file")
        text, ms = transcribe(io.BytesIO(audio))
        self.reply(200, {"text": text, "asr_ms": ms})


ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
