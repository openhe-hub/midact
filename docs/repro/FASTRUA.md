# 把 Skydive（PyRUA-Duplex）的模型换成开源权重

日期：2026-12-25。模型 Fast-RUA-27B-RL（Qwen3.8-27B 微调，权重由 Fast-RUA 的作者发布），跑在一台服务器的两张 L40S 上。
代码从 PyRUA-Duplex 的 `e5b83b2` 分出。文中的视频和录制数据没有放进这个仓库。英文概要见 [README](../../README.md)。

## 结论

- 语音打断能用：6 次真实模型运行，每条指令都在仿真里判定完成。
- 单次回复 1.3–1.6 秒（中位数），之前的 `gpt-6.3-astra` 是 4–6 秒。
- 弱点是放奶酪会碰动碗：6 次里有 3 次，结束时碗已不满足“在盘子上”的判定。
- 样本很少，只用了一个场景和一个种子，不能当成功率看。

## 演示视频：`fastrua_voice_demo.mp4`

一镜到底，1 倍速，1920×1080，语音、字幕和结果卡都是英文。场景与 12 月 23 日的 `voice_duplex_demo.mp4` 相同：LIBERO `libero_goal` 任务 1，种子 40。

| 视频时间 | 发生了什么 |
| --- | --- |
| 0 s | 文字任务：把碗放上炉子 |
| 7.7–9.4 s | 语音 “No, put the bowl on the plate!”。开口时模型在思考，说完时手臂正端着碗移向炉子 |
| 10.0 s | 手臂停稳，说完后 0.56 s |
| 12.8 s | 新动作开始，说完后 3.34 s |
| 18.7 s | 碗放到盘子上，判定完成 |
| 19.7–21.5 s | 语音 “Now put the cream cheese in the bowl.” |
| 42.4 s | 奶酪进碗，判定完成；此刻两项同时为真 |

### 全部尝试

都用真实模型。时间从说完话算起，单位秒。

| 运行 | 切断动作 | 手臂停稳 | 改道后首个动作 | 第二条指令首个动作 | 两条指令 | 结束时碗仍在盘上 |
| --- | --- | --- | --- | --- | --- | --- |
| `text_01`（打字打断） | 0.05 | 0.50 | 约 2.0 | 未算 | 都完成 | 否 |
| `voice_01` | 0.20 | 0.55 | 3.04 | 6.98 | 都完成 | 否 |
| **`voice_02`（成片）** | 0.11 | 0.56 | 3.34 | 7.45 | 都完成 | 是 |
| `voice_03` | 0.12 | 0.55 | 2.06 | 8.65 | 都完成 | 是 |
| `voice_04` | 0.11 | 0.56 | 3.23 | 7.57 | 都完成 | 是 |
| `voice_05` | 0.12 | 0.57 | 3.62 | 5.26 | 都完成 | 否 |

- `voice_01` 之后改过两处：语音触发推迟 0.6 s，因为那次说完话时手臂正好在两个动作之间；“松手”的判定放宽，因为夹爪在碗里张不到原来要求的 0.9。02–05 的设置完全相同。
- 选 `voice_02` 是因为它是改完后的第一次，而且两项最后都成立。它在最后 0.05 s 里碗的判定闪断过一次，属于压线。
- 上次 astra 演示：说完 0.09 s 停，5.30 s 开始新动作。只有一次，框架也不同，对比只作参考。这次停得稍慢，因为要等本地 Whisper 转写和意图判断，再加约 0.45 s 刹车。

### 看视频时要知道

- 手臂动作全部来自模型写的代码，没有脚本动作，也没有模拟模型。
- 模型思考时仿真是静止的；手臂按 LIBERO 的 20 Hz 实时走。
- 语音是 macOS 合成的，由脚本按条件触发：抓稳碗后过 0.6 s 说第一句，第一条完成后说第二句。转写是现场跑的 Whisper large-v3-turbo。
- 语音意图是 Whisper 加我们写的关键词表。仓库的语音接口没有附带分类模型。
- 画面是用录下的仿真状态离线重渲的，动作和时间没有改。

## 更多案例（12 月 25 日晚）

全部是真实模型，1 倍速，语音和字幕是英文。画面用录下的仿真状态重渲，动作和时间没有改。

| 视频 | 内容 | 全部录制次数和结果 |
| --- | --- | --- |
| `fastrua_long_take.mp4` | 三个任务一镜到底：中途改道、盘子被推开、盒子被打掉、“Stop!”、“Okay, continue.” | 6 次。1–4 没做完；5 依次做到，但做第三件时弄坏了前两件；**6（成片）**三件都做到，结束时都成立 |
| `fastrua_two_changes.mp4` | 连续两次改主意 | 4 次都依次做到最后两条指令；结束时碗还在柜顶的只有 1 和 3。成片是第 1 次 |
| `fastrua_robodojo.mp4` | RoboDojo 双臂叠三块积木，中途语音指定哪块放最上面 | 完整录了 3 次，都叠成；**顺序听对的只有第 1 次（成片，`voice_03`）**。另有 2 次作废：`voice_01` 显存不够，`voice_02` 模型服务没起来 |
| `fastrua_duplex_vs_turns.mp4` | 同一模型，边做边听和一问一答并排 | 2 对，都完成 |
| `fastrua_open_vs_closed.mp4` | 开源模型和之前的 `gpt-6.3-astra` 录像并排 | 各 1 次，框架不同，只作参考 |

双工和一问一答的差别（从说完话算起，秒）：

| | 说完后还按旧计划走的步数 | 新动作开始 | 完成 |
| --- | --- | --- | --- |
| 双工 | 11，12 | 2.22，2.08 | 7.31，7.92 |
| 一问一答 | 27，24 | 5.22，4.93 | 11.13，10.54 |

- 推盘子和打掉盒子是我们写的脚本，模型事先不知道，视频里有标注。
- 长镜头每个任务给 600 个控制步，是 LIBERO-PRO 平常上限的两倍（第 1 次用的是 300）。
- “Stop” 和 “continue” 的处理是我们写的，不是模型学会的。

### RoboDojo

- 任务 `stack_blocks`，双臂 ARX X5，种子 2，布局 0，步数上限 550。
- RoboDojo 自己的判定只看是否叠成，不看顺序；“最上面是哪块”由我们按最后的高度检查。
- 两次没听对的，说的都是 “No, the wooden one goes on top.”。模型把木块放到黑块上，再把白块放在最上面，可能把 “on top” 理解成了“放在另一块上面”。听对的那次说的是黑块。
- 仿真比实时慢（约 0.24–0.29 倍）。视频按每秒 25 个控制步计时，加上模型真实的思考时间。
- 打断的方式：Bridge 一次只交一个动作，所以每个控制步都能停。代码在 `src/pyrualean/skydive/fastrua/dojo.py` 和 `scripts/fastrua/robodojo/`。
- 安装和运行前要自己读 Isaac Sim 的许可；接受的话设 `OMNI_KIT_ACCEPT_EULA=YES`，脚本不会替你接受。
- 显存：仿真约 8–9 GB。同卡要留给它，vLLM 用 `MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=4096 MAX_MODEL_LEN=36864 GPU_MEM_UTIL=0.725`，SAM3（`serve.sh sam3 1`）和 ASR 放 GPU 1。比例 0.75 加默认的 48 路并发会不够。
- vLLM 崩溃后可能留下两个 worker。`serve.sh stop vllm` 会等 20 秒，再结束同一进程组里剩下的。

重录一次：先起服务，再 `bash $S/robodojo/run.sh NAME`；`prep.py runs/dojo/NAME` 检查顺序；`REPLAY=NAME bash $S/robodojo/run.sh replay_NAME` 渲染画面；`make_videos.sh dojo` 合成。

## 延迟

单路请求，关闭思考，温度 1.0。表里是中位数 / p90，单位秒；“首条语句”指第一条可执行代码收完，此时手臂就能动。

| 场景 | 设置 | 首 token | 首条语句 | 完整回复 | 生成速度 |
| --- | --- | --- | --- | --- | --- |
| 开头（2 张图，约 8.7k token，22 次） | DFlash2 | 0.72 / 0.73 | 0.83 / 0.88 | 1.25 / 1.42 | 126 tok/s |
| 同上 | 不用 | 0.69 / 0.70 | 1.15 / 1.33 | 2.94 / 3.05 | 30 tok/s |
| 长上下文（中位 11.5 张图、15.8k token，20 次） | DFlash2 | 0.75 / 0.92 | 1.05 / 2.00 | 1.58 / 2.39 | 109 tok/s |
| 同上 | 不用 | 0.68 / 0.83 | 1.82 / 2.32 | 4.02 / 5.15 | 29 tok/s |

- 前缀缓存两种设置都开着。缓存全空时（各 5 次），完整回复是 2.46 s（DFlash2）和 4.27 s（不用）。
- 不开推测解码，长上下文的回复就回到 4 s，和 astra 差不多。提速主要靠 DFlash2。
- 显存：BF16 能放下，vLLM 每张卡约 39–41 GB。显存比例用 0.78，给同卡的其他用户留空间。

## LIBERO 冒烟测试

用 Fast-RUA 自带的框架，种子 20，固定的 10 个任务各跑一次，10/10 成功：
`libero_goal` 0、1、5、8；`libero_spatial` 0、5；`libero_object` 0、5；`libero_10` 0、4。
每个 20–60 s，4–16 次回复。只用来确认部署没问题，不是成功率。

## 适配层怎么做的

Fast-RUA 训练时用的接口和 PyRUA 不同（`robot.find / goto / gripper`，对应 `robo.locate / move_to / set_gripper`）。
所以模型看到的提示词、接口、工具和返回结果都保持 Fast-RUA 原样，双工部分接在下面：

- `episode.py`：流式接收回复，每收完一条语句就执行；打断和新指令走 Duplex 的 `SteeringChannel` 与 `VoiceDuplexStream`。
- `worker.py`：在 Fast-RUA 的沙箱里逐条执行语句。
- `sim_server.py`：每个 50 ms 控制步检查一次打断，最多再走 10 步刹停；按当前指令判定成功。

和原版 Fast-RUA 的差别：

- 每条新指令重新给 300 步预算。
- 判定用 LIBERO 自带的谓词，按词语重合度把口头指令对到场景里的目标。要求更严：成立满 10 步且夹爪已下令张开，或连续成立 60 步。
- 被打断的那次回复，历史里保留代码和“被操作者打断”的说明，再附上操作者的原话和新照片。

## 文件都在哪、各做什么

`src/pyrualean/skydive/fastrua/`（适配层，运行时需要 Fast-RUA 的 `harness/src` 在 `PYTHONPATH` 上）

| 文件 | 作用 |
| --- | --- |
| `play.py` | 跑一次 LIBERO：任务、语音触发时机、录制 |
| `episode.py` | 双工回合：流式执行、打断、改道、新指令 |
| `worker.py` | 沙箱里逐条执行语句 |
| `sim_server.py` | LIBERO 仿真进程：刹停、换目标、脚本扰动、录制 |
| `shared.py` | 回合进程和仿真进程共用的一小块内存 |
| `dojo.py` | RoboDojo 双臂的双工回合 |

`scripts/fastrua/`

| 做什么 | 脚本 |
| --- | --- |
| 环境变量模板 | `genv.example.sh`，复制成工作目录下的 `genv.sh` |
| 起停服务 | `serve.sh vllm / sam3 / asr / gateway / stop`，语音识别服务是 `asr_server.py` |
| 录 LIBERO | `record.sh`（一次）、`batch_more.sh`（全部案例）、`cues_*.json`（说什么、何时说）、`make_clips.sh`（在 Mac 上合成语音） |
| 录 RoboDojo | `robodojo/run.sh`（一次或重渲）、`link.sh`（装进 RoboDojo）、`install.sh`（建环境）、`prep.py`（检查顺序）、`relink.py`（改素材引用）、`policy/` |
| 看一次录制 | `show_run.py`（文字）、`render_demo.sh`（快速视频） |
| 渲染画面 | `cycles.sh`、`render_more.sh`、`render_help.sh`，用到 `export_scene.py`、`render_cycles.py` |
| 合成视频 | `make_videos.sh`，用到 `compose.py` |
| 测试 | `dry_run.sh`（不用模型，`fake_llm.py` 发固定回复）、`smoke.sh`、`smoke_all.sh` |
| 测延迟 | `latency.sh`，用到 `latency_bench.py`、`make_early_prompts.py`、`pick_long.py` |

装环境的步骤在 [FASTRUA_SETUP.md](FASTRUA_SETUP.md)。

## 怎么启动和关闭

都在服务器的工作目录下运行：里面有 `Fast-RUA/`、`weights/`、`work/envs/`、`genv.sh`，本仓库的代码在 `duplex/`。
先看 `nvidia-smi`，确认两张卡够用。服务都只监听 127.0.0.1，日志在 `logs/`，PID 在 `run/`。

```bash
S=duplex/scripts/fastrua
GPU_MEM_UTIL=0.75 bash $S/serve.sh vllm dflash               # 约 1 分钟，好了以后 curl 127.0.0.1:18080/v1/models 有回应
bash $S/serve.sh sam3 1; bash $S/serve.sh asr                # 都放 GPU 1
bash $S/record.sh voice_06                                   # 录一次，写到 runs/demo/voice_06
python3 $S/show_run.py runs/demo/voice_06
bash $S/render_demo.sh runs/demo/voice_06 runs/demo/voice_06/video.mp4
for s in vllm sam3 asr; do bash $S/serve.sh stop $s; done    # 用完关掉，再看一次 nvidia-smi
```

冒烟测试还要先起 `serve.sh gateway`。RoboDojo 要用上面写的那组显存设置起 vLLM。
