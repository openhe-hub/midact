# my-skydive-robo

my-skydive-robo is a full-duplex robot agent that can be interrupted by voice. A fine-tuned Qwen3.8-27B writes Python
that moves a robot arm in simulation. The code runs while the model is still writing it, and a spoken
correction stops the arm mid-motion and makes the model plan again from where the arm is.

It is built on [PyRUA and PyRUA-Duplex](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex) and on the harness
and released weights of [Fast-RUA](https://github.com/roboterax/Fast-RUA). We did not train the model.
**This is a derived project. It is not affiliated with or endorsed by the authors of PyRUA or Fast-RUA.**
The upstream README is kept at [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

Everything here runs in simulation, with synthetic speech. It has not been tried on a real robot.

## How it works

1. **Act while decoding.** The model replies with a Python cell. Each complete statement is executed as soon as it
   has been streamed, so the arm starts to move before the reply is finished.
2. **Listen while acting.** An utterance is transcribed by Whisper and sorted by a word list into stop, continue,
   or new instruction. The simulator checks for an interruption at every control step (50 ms on LIBERO), then
   brakes and holds.
3. **Re-plan.** The rest of the reply is cancelled. The next request contains the code that ran, a note that the
   operator interrupted it, the operator's words, and new camera pictures.
4. **Continue.** Follow-up instructions run in the same scene and the same conversation.

SAM3 finds the objects that the model names. The model runs on vLLM with DFlash2 speculative decoding.

The model was trained on Fast-RUA's prompt, robot functions and tools, which differ from PyRUA's. my-skydive-robo
therefore leaves everything the model sees as in Fast-RUA and puts the streaming, interruption and voice parts
of PyRUA-Duplex underneath.

| Module in `src/pyrualean/skydive/fastrua/` | Role |
| --- | --- |
| `episode.py` | full-duplex episode: streaming, interruption, re-planning, follow-up instructions |
| `worker.py` | runs a cell statement by statement in Fast-RUA's sandboxed worker |
| `sim_server.py` | LIBERO server: braking, changing goals, scripted disturbances, recording |
| `dojo.py` | the same episode for RoboDojo's two-arm robot |
| `play.py` | command line for one LIBERO episode with timed utterances |

## What we added to upstream

- The adapter above, which connects PyRUA-Duplex to Fast-RUA's harness and a locally served open model.
- A speech service (Whisper and a word list), because upstream names an intent classifier but ships none.
- Resuming after a spoken "stop".
- Voice control for RoboDojo's `stack_blocks`.
- Scripts for serving, recording, latency tests, re-rendering and video ([`scripts/fastrua`](scripts/fastrua)), and the
  tools of an earlier round on the unmodified upstream command line ([`scripts/repro`](scripts/repro)).
- A fix in `src/pyrualean/play.py`: `--duplex --api-protocol openai_tools` stopped at start-up because two transport
  settings were passed twice.

The rest of `src/`, `install/`, `serve/`, `eval/`, `benchmarks/`, `integrations/` and `tests/` is upstream's code. The Python
package keeps its upstream name, `pyrualean`.

## Installation

We used one Linux server with two 48 GB NVIDIA L40S cards. The model takes about 39–41 GB on each card.

Everything lives in one work folder, with this repository in `duplex/`:

```bash
export FR=/path/to/work-folder; mkdir -p "$FR/weights"; cd "$FR"
git clone https://github.com/openhe-hub/my-skydive-robo.git duplex
git clone https://github.com/roboterax/Fast-RUA.git
git -C Fast-RUA checkout e1833be87b76a24d3c88aa76b9a32e22a8a583f8
cp duplex/scripts/fastrua/genv.example.sh genv.sh      # then set the two paths in its first export line
```

Put these into `weights/`:

| Path | Source |
| --- | --- |
| `Fast-RUA-27B-RL/` | [Haodong082399/Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL), revision `5b1079a2` |
| `Qwen3.8-27B-DFlash2/` | [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| `sam3.pt` | [facebook/sam3](https://huggingface.co/facebook/sam3); access must be requested from Meta |
| `fwhisper/` | [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) in faster-whisper (CTranslate2) format |

Then create the environments for the model server, the harness, LIBERO and, if wanted, RoboDojo and Blender. The
commands and pinned versions are in [docs/repro/FASTRUA_SETUP.md](docs/repro/FASTRUA_SETUP.md) (in Chinese). They are the
steps we took on one machine. We have not repeated them from scratch as one script.

RoboDojo needs NVIDIA Isaac Sim. Read its licence first. The scripts run only if you set `OMNI_KIT_ACCEPT_EULA=YES`.

## Quick start

The spoken lines are made with macOS `say`; any 16 kHz mono WAV files with the same names work too.

```bash
bash scripts/fastrua/make_clips.sh clips               # on a Mac; copy clips/ to $FR/duplex/clips
```

On the server, in the work folder:

```bash
S=duplex/scripts/fastrua
bash $S/dry_run.sh                                     # adapter and simulator only, with fixed replies
GPU_MEM_UTIL=0.75 bash $S/serve.sh vllm dflash         # about a minute; ready when 127.0.0.1:18080/v1/models answers
bash $S/serve.sh sam3 1
bash $S/serve.sh asr
bash $S/record.sh voice_01                             # one episode, written to runs/demo/voice_01
python3 $S/show_run.py runs/demo/voice_01              # what happened, as text
bash $S/render_demo.sh runs/demo/voice_01 runs/demo/voice_01/video.mp4
```

Stop the services:

```bash
for s in vllm sam3 asr; do bash $S/serve.sh stop $s; done
```

The services listen on 127.0.0.1 only. Logs are in `logs/`, process ids in `run/`. What is said, and when, is set in
`cues_*.json`; the format is described in `play.py`. RoboDojo episodes are started with `robodojo/run.sh` and need
less memory for the model; the settings are in [docs/repro/FASTRUA.md](docs/repro/FASTRUA.md).

The upstream command line still works with other models, inside upstream's LIBERO environment:

```bash
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --model "$MODEL" --base-url "$BASE_URL" --api-key-env MODEL_API_KEY --out runs/upstream --duplex
```

Tests, without a simulator or a model:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,xpolicylab]'
PYTHONPATH=/path/to/Fast-RUA/harness/src python -m pytest -q     # without Fast-RUA, the 5 import tests of the adapter fail
```

## What we tried

These are small numbers of demonstration runs, mostly one scene and one seed. They are not success rates.
All runs are listed in [docs/repro/FASTRUA.md](docs/repro/FASTRUA.md) (in Chinese).

**LIBERO** (`libero_goal` task 1, seed 40)

| Test | Runs | Result |
| --- | --- | --- |
| One interruption, then a follow-up task | 6 (1 typed, 5 spoken) | every instruction completed in all 6 |
| Two changes of mind | 4 | the final two instructions completed in all 4 |
| Three tasks with disturbances, "stop" and "continue" | 6 | all three completed in turn in 2 |
| Smoke test with Fast-RUA's own evaluation, 10 fixed tasks | 1 each | 10 of 10 |

In the five spoken runs of the first test the arm was at rest 0.55–0.57 s after the end of the sentence, and the first
new motion came after 2.06–3.62 s.

The same model with and without full duplex, two pairs, seconds after the end of the sentence:

| | Control steps still spent on the old plan | First new motion | Task done |
| --- | --- | --- | --- |
| Full duplex | 11, 12 | 2.22, 2.08 | 7.31, 7.92 |
| Turn by turn | 27, 24 | 5.22, 4.93 | 11.13, 10.54 |

**RoboDojo** (`stack_blocks`, two ARX X5 arms, seed 2, layout 0): three complete runs. All three stacked the blocks, one
in the spoken order.

**Latency** of a complete reply, median, one request at a time:

| | With DFlash2 | Without |
| --- | --- | --- |
| Start of an episode (22 requests) | 1.25 s | 2.94 s |
| Long context (20 requests) | 1.58 s | 4.02 s |

## Known limitations

- **Later work can undo earlier work.** In the first test the bowl was no longer on the plate at the end in 3 of 6 runs.
  After two changes of mind the bowl was no longer on the cabinet in 2 of 4. In the three-task test, 4 of 6 runs did
  not finish, 1 finished each task but undid the first two, and 1 ended with all three in place.
- **Spoken order on RoboDojo was followed in 1 of 3 complete runs.** In the other two the operator asked for the wooden
  block on top and the white one ended there. RoboDojo's own check does not look at the order. Two further starts
  were void (out of GPU memory; model server not running).
- **The simulation stands still while the model thinks.** A real scene would not. Isaac Sim also ran at about a quarter of
  real time.
- **Speech is synthetic and its timing is scripted.** There is no microphone input or end-of-speech detection.
- **Intent comes from a word list.** Phrases outside it are treated as a new instruction. The Fast-RUA setup is
  English only.
- **"Stop" and "continue" are our rules**, not something the model learned.
- **Disturbances are scripted** (a pushed plate, a dropped box). The model is not told about them.
- **Goals are checked more strictly than in LIBERO, and matched by words.** A spoken instruction is mapped to the LIBERO
  goal with the most similar wording, so an instruction without a matching goal cannot be judged.
- Each instruction gets a new budget of 300 control steps; the three-task test used 600 (300 in its first run).

## Credits and licences

The code in this repository is under the [Apache License 2.0](LICENSE), like upstream. [NOTICE](NOTICE) lists the
adapted code and the changed upstream files. No model weights, simulator assets or videos of our runs are included.
Except for the first row and the adapted code named in NOTICE, the components below are installed separately under
their own terms. Licences were read at the linked sources on 26 December 2026.

| Component | Used for | Licence |
| --- | --- | --- |
| [PyRUA / PyRUA-Duplex](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex) | the base of this repository; streaming, interruption, voice channel | Apache 2.0 |
| [Fast-RUA](https://github.com/roboterax/Fast-RUA) | harness, prompt and tools of the model; serving scripts | Apache 2.0 |
| [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | the fine-tuned weights, trained and released by the Fast-RUA authors | Apache 2.0 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | base model of those weights | Apache 2.0 |
| [Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) ([code](https://github.com/z-lab/dflash)) | draft model for speculative decoding | weights Apache 2.0, code MIT |
| [SAM3](https://github.com/facebookresearch/sam3) ([RLinf's fork](https://github.com/RLinf/sam3)) | finding objects | Meta's [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE); access to the weights must be requested |
| [Whisper](https://github.com/openai/whisper), [large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | speech recognition | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | running Whisper | MIT |
| [vLLM](https://github.com/vllm-project/vllm) | model server | Apache 2.0 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/RLinf/LIBERO-PRO) | simulated tasks | MIT; the [asset download](https://huggingface.co/datasets/RLinf/LIBERO-PRO-assets) states no licence of its own |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | physics for LIBERO | Apache 2.0 |
| [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | two-arm tasks | code MIT, [assets](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) Apache 2.0 |
| [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | policy interface of RoboDojo | Apache 2.0 |
| [Isaac Sim 5.1](https://pypi.org/project/isaacsim/5.1.0/) | simulator for RoboDojo | the pip package we used is marked NVIDIA Proprietary Software; the [source repository](https://github.com/isaac-sim/IsaacSim) is Apache 2.0, with separate NVIDIA terms for Omniverse Kit and assets |
| [Blender](https://pypi.org/project/bpy/) (`bpy`) | optional re-rendering of recordings | GPL 3.0 |

If you use this work, please cite PyRUA-Duplex and PyRUA-Coder ([BibTeX](docs/UPSTREAM_README.md#citation)) and
[Fast-RUA](https://arxiv.org/abs/2612.06021).
