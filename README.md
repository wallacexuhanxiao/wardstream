# streaming_vlm：把 streaming VLM 技术用到热成像病房监测上

所有计算都在 Hopper 上跑，本机只放代码和结果。结论见 `REPORT.md`。

- 集群工程目录：`/scratch/e0985859/wardstream`
- 项目号：`CFP04-CF-057`

## 仓库里不包含的东西

- 原始热成像视频、`demo/frames/` 里的帧和 `demo/data_*.js`：都是病人画面或由它逐帧算出的数据，只放在本地和 Hopper 上，用 `make_demo.py` 重新生成。
- 原 pipeline 的代码（Hopper 上的 `baseline_code/`，`pipeline_signals.py` 要用）和 Qwen3-VL-8B 权重。
- `gt/` 里的参考答案是 Claude 看缩略图标的，还没有人工复核。

## 文件

| 文件 | 作用 |
|---|---|
| `clips_manifest.json` | 评测集：31 段干净的原始热成像片段（c01–c31，约 59 分钟），以及每段对应的原始路径 |
| `gt/segments.csv` | 参考答案（逐秒）。由 Claude 看每 3 秒一帧的联系表标注，**需要人工复核**。`-1` / `unknown` / `x` 表示不计分 |
| `gt/events.csv` | 事件参考答案：翻身（仰卧↔侧卧）、下床，误差约 ±3 s |
| `wardstream.py` | **主系统**：把多段片段拼成一路长流连续处理。功能：<br>1. 每帧只编码一次<br>2. GPU 上只留系统提示（sink）和最近 `--window` 帧<br>3. 每 `--step` 秒做一次 Yes/No 触发，决定是否生成完整状态；变化被连续两次确认后，推送一句话提醒<br>4. 被挤出窗口的帧，KV 卸载到 CPU，按问题检索取回（ReKV），每 `--qa-every` 秒问一次回溯问题，用 `--qa-methods` 指定的方式各答一遍<br>输出：`steps.jsonl`、`alerts.jsonl`、`qa.jsonl`、`timeline.csv`、`stats.json` |
| `pipeline_signals.py` | 用原 pipeline 的同一套模块和逐帧逻辑跑每段片段，但不画图、不写视频，只把每一帧的读数写到 `signals/<clip>.jsonl`，严格因果。记录的读数：<br>- 姿势状态机的判断（仰卧 / 侧卧 / 坐在床边 / 不在床上）<br>- 病人是否在床上、是否在床边<br>- 其他人数<br>- 三路重复动作计数<br>- 病人骨架和其他人的框<br>`wardstream.py --perception text|marks|both --signals signals` 把这些读数作为每帧前的文字，和 / 或画在画面上，再交给 VLM |
| `wardstream.py` 主动开口选项 | `--trigger-detector`：原 pipeline 读数变化时唤醒 VLM；`--trigger-diff 16`：画面突变时唤醒；`--trigger-head`：线性信息头唤醒（三者可同时开）。<br>`--alert-rule change`：候选变化来自 VLM 和检测器，同一变化只播报一次；加 `--verify` 时，每个候选先问一个针对性的 Yes/No，并要求检测器一致。核对记录写到 `verify.jsonl`。<br>`--alert-fields patient_state`：只推送躺 / 坐 / 下床；`--flipback 10`：10 s 内不播报变回原状态。当前推荐配置是 `ws.pbs` 的 `stateflip` 阶段。<br>评分时加 `eval_wardstream.py --alert-fields state`，只算状态提醒和状态变化 |
| `train_head.py` | MMDuet 式"信息头"：Qwen3-VL 冻结不动，只在每帧最后一个视觉 token 的最终隐藏状态上训一个线性层（logistic regression），判断"这一帧值不值得开口"。<br>- 特征来自 `wardstream.py --features-only --dump-features`<br>- 标签：变化发生后 0–3 s 内的帧<br>- 按片段分 5 折交叉拟合：每段只用没见过它的那个头打分<br>- 正则强度 C 和累加阈值只在训练折上选<br>输出 `heads/info_head.npz`，用 `wardstream.py --trigger-head` 加载 |
| `eval_wardstream.py` | 给 `wardstream.py` 的运行打分：把参考答案按 `stats.json` 里的片段偏移拼到流时间轴上，评监测、提醒精确率和召回、回溯问答（含检索诊断）和开销。加 `--serve <前缀>` 时，再汇总多床并发的结果 |
| `make_demo.py`, `demo/` | 回放演示：每个流时间秒存一张 VLM 实际看到的帧，加上检测器文字和框、唤醒来源、VLM 回答、开口前核对、推送给护士的提醒和参考答案。每条提醒按 `eval_wardstream.py --alert-fields state` 的口径标成命中 / 状态对 / 报错 / 无标签。在 Finder 里双击 `demo/index.html` 就能看；画面是病人的热成像，只在本地看 |
| `vllm_stream.py` | 对照组：同一套主动提醒流程（推荐配置）改用 vLLM 0.11.0 部署。每次调用把系统提示和最近 4 帧作为新请求发出，开前缀缓存；信息头的唤醒从 `--replay-head` 指定的运行里回放。输出格式和 `wardstream.py` 相同，`eval_wardstream.py` 可以直接打分 |
| `compare_engines.py` | 对比两种部署：实时倍数、各类调用的耗时、调用 / 核对 / 提醒次数，以及两边在同一步回答是否一致 |
| `ws.pbs` | `wardstream.py` 的作业脚本。`streams` 阶段跑两路长流 S1（1 号床，7 段）和 S2（其余 24 段）；`serve` 阶段在一张卡上同时起 `WS_SERVE_N` 路，用 barrier 同步启动 |
| `stream_vlm.py` | 窗口式 streaming VLM：每 2 s 取最近 4 帧（1 fps），让模型输出 JSON 状态。可选：`--memory ledger`（文字账本记忆）、`--gate`（画面没变就跳过）、`--crop bed`（裁剪床位）、`--hints`（热成像提示） |
| `stream_kv.py` | KV cache 版 streaming：每帧只编码一次并追加到 LLM 的 KV cache，问完回滚。回答方式 `--answer mcq`（选择题打分）或 `json`（生成 JSON）。缓存策略：`full` / `window` / `redundancy` / `event`，对照组 `reprefill`。`event` 策略用 `--trigger` 决定什么样的帧被固定保留成锚点：`vlm`（模型自己的判断变了，默认）、`vlm_state`（只看状态变化）、`pipe`（原 pipeline 的状态变了，配 `--pipe-run`）、`oracle`（参考答案的状态变了，仅作上限诊断，配 `--gt`）、`diff`（画面和上一个锚点差异超过 `--diff-thr`）、`uniform`（每 `--every` 秒一帧）、`sink`（流开头的几帧） |
| `anchor_stats.py` | 统计各种锚点触发方式每分钟触发几次，用来挑阈值（不读参考答案） |
| `compare.py` | 按片段做配对 bootstrap：某个方案比参考方案好，是不是靠一两段视频撑起来的。输出差值的 95% 区间和每段的离床召回 |
| `kvpar.pbs` | 在一张 GPU 上同时跑多组 `stream_kv.py`（默认 5 组，`WS_PAR` 可调）。每组约 19 GB 显存。这样测出的延迟偏高一点，`stats.json` 里记了 `concurrent` |
| `run_baseline.py` | 运行原来的 pipeline（YOLOv8-Pose + 跟踪 + 随机森林 + 规则），关闭 OCR，修复无界面环境下的报错 |
| `evaluate.py` | 逐秒评测：状态 / 姿势 / 是否有其他人 / 是否在运动，以及翻身、下床事件的 F1 和算力开销 |
| `analyze_hybrid.py` | 快慢双路径的离线模拟：原 pipeline 发生变化时才调用 VLM |
| `job.pbs` | PBS 作业脚本。按计划文件逐行执行，每行格式：`名字 \| 类型 \| python \| 模型 \| 参数` |
| `plans/*.txt` | 已经跑过 / 正在跑的实验计划 |
| `results/` | 从集群拉回来的评测结果 |

## 在 Hopper 上跑

先写一个计划文件，例如 `plans/new.txt`：

```text
my_run | vlm | /scratch/e0985859/semantic_verifier/venvs/vllm-0.9.2-existing-torch/bin/python | <Qwen2.5-VL-7B 快照路径> | --memory ledger --gate 4.5
```

提交作业：

```bash
cd /scratch/e0985859/wardstream/logs && qsub -q auto -l walltime=06:00:00 -l select=1:ncpus=12:mem=128gb:ngpus=1 -N ws_new -v WS_PLAN=/scratch/e0985859/wardstream/plans/new.txt /scratch/e0985859/wardstream/code/job2.pbs
```

评测（在登录节点跑就行，计算量很小）：

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/evaluate.py --runs runs --gt gt --manifest clips_manifest.json --out logs/eval
```

和参考方案做配对比较（同样在登录节点跑）：

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/compare.py --runs runs --gt gt --manifest clips_manifest.json --ref kvj_window4 --cmp kvj_event_w4_a8,kvj_evpipe_a8 --out logs/compare
```

在一张卡上并发跑多组 KV 实验（登录 shell 里才有 `qsub`，用 ssh 远程执行时要套一层 `bash -lc`）：

```bash
qsub -q auto -l walltime=04:00:00 -l select=1:ncpus=12:mem=200gb:ngpus=1 -N ws_ev2a -v WS_PLAN=/scratch/e0985859/wardstream/plans/ev2_a.txt,WS_PAR=5 /scratch/e0985859/wardstream/code/kvpar.pbs
```

跑 WardStream 的长流和多床并发（约 1 小时），然后打分：

```bash
ssh nus-hopper "bash -lc 'qsub -q auto -l walltime=05:00:00 -l select=1:ncpus=12:mem=200gb:ngpus=1 -N ws_main -v WS_TAG=ws /scratch/e0985859/wardstream/code/ws.pbs'"
```

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/eval_wardstream.py --runs runs --names ws_s1,ws_s2 --gt gt --out logs/ws_eval --serve ws_serve
```

先在 CPU 上提取原 pipeline 的逐帧读数（约 10 分钟），再跑三种输入方式（文字 / 画框 / 两者都用）的长流：

```bash
cd /scratch/e0985859/wardstream && ORT_THREADS=4 venv_baseline/bin/python code/pipeline_signals.py --manifest clips_manifest.json --clips clips --code baseline_code --out signals
```

```bash
ssh nus-hopper "bash -lc 'qsub -q auto -l walltime=02:30:00 -l select=1:ncpus=12:mem=200gb:ngpus=1 -N ws_percep -v WS_TAG=ws,WS_PHASES=percep /scratch/e0985859/wardstream/code/ws.pbs'"
```

增强主动开口：在带检测器文字的特征上重训线性头，再跑核对（`wspa`）和不核对（`wspn`）两组长流（约 20 分钟）。`prosmoke` 阶段先用 2 分钟检查代码：

```bash
ssh nus-hopper "bash -lc 'qsub -q auto -l walltime=02:00:00 -l select=1:ncpus=12:mem=200gb:ngpus=1 -N ws_pro -v WS_TAG=ws,WS_PHASES=prosmoke+featp+trainp+proactive /scratch/e0985859/wardstream/code/ws.pbs'"
```

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/eval_wardstream.py --runs runs --names wspa_s1,wspa_s2 --gt gt --out logs/ws_eval_wspa
```

只推送躺 / 坐 / 下床的推荐配置（需要先有 `heads/info_head_text.npz`），然后打分：

```bash
ssh nus-hopper "bash -lc 'qsub -q auto -l walltime=01:00:00 -l select=1:ncpus=12:mem=200gb:ngpus=1 -N ws_flip -v WS_TAG=ws,WS_PHASES=stateflip /scratch/e0985859/wardstream/code/ws.pbs'"
```

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/eval_wardstream.py --runs runs --names wspf_s1,wspf_s2 --gt gt --out logs/ws_eval_wspf --alert-fields state
```

生成回放演示（在 Hopper 登录节点上约 20 s），再拉回本地：

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/make_demo.py --runs runs --names wspf_s1,wspf_s2 --clips clips --manifest clips_manifest.json --signals signals --gt gt --out demo
```

```bash
cd streaming_vlm && ssh nus-hopper 'cd /scratch/e0985859/wardstream && tar cf - demo/frames demo/data_*.js' | tar xf -
```

和 vLLM 部署对照（REPORT 3.9 节）。vLLM 0.11.0 装在单独的环境 `venvs/vllm` 里；单床只需 1 张 GPU、8 核、64 GB 内存，可以排 interactive 队列（最长 2 小时，每人同时 1 个作业）：

```bash
ssh nus-hopper "bash -lc 'qsub -q interactive -l walltime=01:00:00 -l select=1:ncpus=8:mem=64gb:ngpus=1 -N ws_vllm -v WS_TAG=ws,WS_PHASES=vlsmoke+vllmcmp /scratch/e0985859/wardstream/code/ws.pbs'"
```

```bash
cd /scratch/e0985859/wardstream && venv_baseline/bin/python code/compare_engines.py --runs runs --pairs wspx_s1:wsvl_s1,wspx_s2:wsvl_s2 --out logs/engine_cmp
```

给 vLLM 版改发 8 帧和 16 帧（`WS_PHASES=vlwin`，结果名 `wsvl8_*`、`wsvl16_*`），检查效果差距是不是来自更早的上下文。

训练信息头并用它重跑长流（`WS_PHASES` 里三个阶段可以分开跑）：

```bash
ssh nus-hopper "bash -lc 'qsub -q auto -l walltime=02:00:00 -l select=1:ncpus=12:mem=128gb:ngpus=1 -N ws_head -v WS_TAG=ws,WS_PHASES=features+train+head /scratch/e0985859/wardstream/code/ws.pbs'"
```

## 踩过的坑

- **原 pipeline 跑得极慢**：onnxruntime 默认按整台机器的核数开线程，在 12 CPU 的作业里线程严重争抢。已在 `run_baseline.py` 里固定为 8 个线程。
- **原 pipeline 结果被截断**：无界面的 OpenCV 不支持 `cv2.destroyAllWindows()`，报错会导致每段最后一个片段没有写进 CSV。已在 `run_baseline.py` 里替换成空函数。
- **Qwen2.5-VL 显存不够**：一次批 32 个窗口（128 张 768×576 的图）会 OOM，现在默认批大小是 8。
- **Qwen3-VL 跑不起来**：要用 `pt27cu128` 环境（transformers 5.2）。这个环境没有 `accelerate`，所以加载时不能用 `device_map`；它的 OpenCV 需要 X11 兼容库，`job.pbs` 已自动设置 `LD_LIBRARY_PATH`。
- **作业中途退出**：`/scratch` 是网络文件系统，作业运行时不要整体覆盖它正在读的计划文件。现在的 `job2.pbs` 启动时就把计划整个读进内存。
- **KV 打分失真**：答案词的首个 token 可能被切成泛化碎片（如 sitting → `s`），导致选项概率没有区分度。现在改用 A/B/C 字母和 Yes/No，它们都是单个 token。
- **vLLM 装不上**：容器设了 `PIP_CONSTRAINT`，把 pydantic 锁在 2.10.6，和 vLLM 0.11.0 冲突。在新环境里安装前先 `unset PIP_CONSTRAINT`。另外登录节点的 `/tmp` 只有约 1.5 GB，pip 下载会报"磁盘空间不足"，要把 `TMPDIR` 设到 `/scratch` 下。
- **vLLM 引擎起不来（`libcuda.so cannot found`）**：Triton 按容器登记的路径 `/usr/local/cuda/compat/lib` 找驱动，但这个路径在计算节点上不存在。`ws.pbs` 里已设 `TRITON_LIBCUDA_PATH=/.singularity.d/libs`，指向 Singularity 挂进来的驱动。
- **单床作业不用要 200 GB 内存**：200 GB 是给 ReKV 的 CPU 存档和多床压测准备的。不开存档的单床作业实际只用约 23 GB，申请 64 GB 就够了。
