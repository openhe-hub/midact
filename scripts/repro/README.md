# Voice demos on the upstream harness

Tools from the first round (23 December 2026): spoken interruptions with the unmodified PyRUA-Duplex command
line and any model behind an OpenAI-compatible endpoint. The fine-tuned model has its own tools in
[`../fastrua`](../fastrua).

You need upstream's LIBERO and SAM3 environments ([install guide](../../install/README.md)), a Whisper
checkpoint in Transformers format, and an endpoint you are allowed to use.

```bash
export BASE_URL=http://127.0.0.1:30000/v1 MODEL=your-model MODEL_API_KEY=...    # your own endpoint
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0 &                    # SAM3 environment
python scripts/repro/asr_server.py --model-dir /path/to/whisper-large-v3-turbo --port 8456 &
bash scripts/repro/make_clips.sh clips                                          # on macOS: synthetic speech
mkdir -p runs/voice_01; sed "s|CLIPS|$PWD/clips|" scripts/repro/cues_en_zh.json > runs/voice_01/cues.json
python scripts/repro/voice_demo.py --rec runs/voice_01/rec --cues runs/voice_01/cues.json -- \
  --robot libero_xpl --suite libero_goal --task 1 --seed 40 --max-episode-steps 900 \
  --model "$MODEL" --base-url "$BASE_URL" --api-key-env MODEL_API_KEY --api-protocol openai_tools \
  --max-turns 30 --max-replies 36 --budget-s 420 --sam3-endpoint 127.0.0.1:8455 --out runs/voice_01/episode \
  --duplex --duplex-bilingual --duplex-continuous --steering-stdin \
  --voice-asr-url http://127.0.0.1:8456 --voice-sys1-url http://127.0.0.1:8456
python scripts/repro/render_demo.py runs/voice_01/rec runs/voice_01/video.mp4 --model-label "$MODEL"
```

| File | Purpose |
| --- | --- |
| `voice_demo.py`, `cues_*.json`, `goals.py` | record an episode with timed utterances and disturbances, judged by LIBERO's predicates |
| `asr_server.py` | Whisper plus our word lists for the intent (upstream ships no intent model) |
| `make_clips.sh` | the spoken lines, with macOS `say` |
| `render_demo.py`, `compose_demo.py`, `compose_pair.py` | videos from a recording |
| `export_scene.py`, `render_cycles.py` | re-render the recorded states in Blender |
| `mock_model.py`, `look.py` | fixed replies for testing the recorder; a look at the scene |
| `robodojo/`, [`robodojo_adapter.patch`](../../docs/repro/robodojo_adapter.patch) | the voice channel for upstream's RoboDojo adapter |
| `pair_protocol.md.txt` | the rules of the side-by-side comparison, written before it was run (its wrapper script `run_pair.sh` is not included) |
