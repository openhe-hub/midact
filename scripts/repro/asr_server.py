"""Local Whisper service: OpenAI-style POST /v1/audio/transcriptions, one worker thread.

Runs the repository's own WhisperAsrWorker (local Transformers checkpoint).  It is a separate
process because install/libero.sh installs a CPU build of torch while `--voice-whisper-dir`
always loads the model on "cuda": inside the LIBERO environment that flag cannot work.
    python asr_server.py --model-dir models/whisper-large-v3-turbo --port 8456
"""
import argparse
import os
import re
import tempfile

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile

from pyrualean.skydive.voice import WhisperAsrWorker

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--port", type=int, default=8456)
p.add_argument("--device", default="cuda")
a = p.parse_args()
worker = WhisperAsrWorker(model_dir=a.model_dir, device=a.device)
app = FastAPI()


@app.get("/healthz")
def healthz():
    return {"ok": True, "model_dir": a.model_dir}


@app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile = File(...), model: str = Form(""), language: str = Form("")):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        fh.write(file.file.read())
    try:
        text, ms = worker.transcribe(fh.name)
    finally:
        os.unlink(fh.name)
    return {"text": text, "asr_ms": round(ms, 1)}


# -- spoken intent, for --voice-sys1-url -----------------------------------------------------------
# The repository names a FastSys1 audio classifier but does not ship one.  This stand-in is ours:
# Whisper, then word lists.  Short halts are STOP, encouragement is CONTINUE_OK, the rest redirects.
HALT = {"stop", "stop stop", "stop now", "halt", "freeze", "停", "停下", "停停", "停一下", "快停", "快停下"}
CHEER = re.compile(r"(很好|不错|继续|good|nice|great|perfect|keep going|go on|go ahead|carry on|continue)", re.I)
ORDER = re.compile(r"(放|拿|打开|关|换|别|不要|改|put|place|pick|open|close|turn|move|instead|don.t|not )", re.I)


def intent_of(text: str) -> str:
    plain = re.sub(r"[^\w\s]", " ", text).lower()
    plain = re.sub(r"\s+", " ", plain).strip()
    if plain in HALT or plain.replace(" ", "") in HALT:
        return "STOP"
    if not plain:
        return "NOISE"
    if CHEER.search(plain) and not ORDER.search(plain):
        return "CONTINUE_OK"
    return "INTERRUPT_REDIRECT"


@app.post("/v1/classify_wav")
def classify(body: dict):
    text, ms = worker.transcribe(body["wav_path"])  # same machine: the path is enough
    return {"intent": intent_of(text), "confidence": 1.0, "latency_ms": round(ms, 1), "transcript": text}


uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="info")
