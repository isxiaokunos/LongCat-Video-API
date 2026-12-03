# LongCat-Video-API 接口说明

安装、模型下载、启动检查与配置以 [项目首页](../README.md) 为准。API 默认常驻单卡推理，监听 `127.0.0.1:11536`，无内置认证；需远程访问时先配置网络访问控制。

```bash
bash start.sh check
bash start.sh start
curl -fsS http://127.0.0.1:11536/healthz
```

常驻模式应等待 `model_loaded=true` 后提交任务。Swagger：`http://127.0.0.1:11536/docs`。下文默认示例素材位于项目 `assets/`。

## 3. 上传文件生成视频

所有 `/v1/*` 接口均**无需 API Key 或 Authorization 请求头**。输入类型使用 `multipart/form-data`，避免将视频图片、音频转换成 base64。服务器会把上传文件写入独立任务目录。

### 单人：图片 + 音频（AI2V）

```bash
cd /opt/LongCat-Video-API
curl -sS -X POST http://127.0.0.1:11536/v1/generations \
  -F 'mode=ai2v' \
  -F 'prompt=A western man is speaking naturally, subtle head movements.' \
  -F 'image=@assets/avatar/single/man.png' \
  -F 'audio_person1=@assets/avatar/single/man.mp3' \
  -F 'resolution=480p' \
  -F 'num_segments=1' \
  -F 'use_distill=true' \
  -F 'mix_steps=4' \
  -F 'mix_alpha=1.0' | tee /tmp/longcat_job.json | jq

JOB_ID=$(jq -r .id /tmp/longcat_job.json)
```

> 官方示例 MP3 约 81.95 秒，但 `num_segments=1` 仅生成约 **3.72 秒**。此接口不会自动匹配原音频长度，除非指定 `auto_segments=true`。

### 单人：文字 + 音频（AT2V）

```bash
curl -sS -X POST http://127.0.0.1:11536/v1/generations \
  -F 'mode=at2v' \
  -F 'prompt=A Chinese woman in a professional studio is speaking confidently.' \
  -F 'audio_person1=@assets/avatar/single/man.mp3' \
  -F 'resolution=480p' \
  -F 'num_segments=1' | jq
```

不传 `image`；模型基于文本描述生成角色。

### 双人：一张人物合照 + 两段音频（Multi AI2V）

```bash
curl -sS -X POST http://127.0.0.1:11536/v1/generations \
  -F 'mode=multi_ai2v' \
  -F 'prompt=Two people in a recording studio are speaking and interacting.' \
  -F 'image=@assets/avatar/multi/sing.png' \
  -F 'audio_person1=@assets/avatar/multi/sing_man.WAV' \
  -F 'audio_person2=@assets/avatar/multi/sing_woman.WAV' \
  -F 'audio_type=para' \
  -F 'num_segments=1' | jq
```

- `audio_type=para`：同时混音。官方代码会将两段音频截取至共同的最短长度。
- `audio_type=add`：先播放 person1，再播放 person2，构造顺序音轨。
- 仅传 `audio_person1` 或仅传 `audio_person2` 也允许使用双人模式，另一个人采用静音音轨。
- `bbox` 是可选的 JSON 字符串。坐标为 `[ymin, xmin, ymax, xmax]`，必须两个角色都传，否则不传：

```bash
-F 'bbox={"person1":[100,100,650,600],"person2":[100,650,650,1200]}'
```

坐标需按**原始输入图片像素**填写。`others` 也可选：`"others":[y1,x1,y2,x2,...]`。

## 4. 长视频 / 自动匹配音频长度

手动指定段数：

```bash
-F 'num_segments=5' \
-F 'ref_img_index=10' \
-F 'mask_frame_range=0' \
-F 'save_every_segment=true'
```

或让 API 根据上传音频时长计算段数：

```bash
-F 'auto_segments=true'
```

不传 `segment_seconds` 时，保持官方每段 93 帧、后续新增 80 帧、25 FPS，预计时长为 `（93 + 80 × (段数-1)）/25` 秒。

可选传入一个秒数，该任务所有段统一使用，例如：

```bash
-F 'segment_seconds=6' \
-F 'auto_segments=true'
```

`segment_seconds` 表示**包含续接重叠区的整段时长**，传参范围为 **4～15 秒（含边界，支持小数）**，超出范围返回 HTTP 422；不传仍使用原默认 93 帧。
按 25 FPS 向上对齐到 `4n+1` 帧，因此传 `6` 得到 153 帧（6.12 秒），后续每段扣除 13 帧重叠后新增 5.60 秒。传 `4` 对齐为 101 帧（4.04 秒），传 `15` 对齐为 377 帧（15.08 秒）；4～15 秒限制针对输入参数，对齐后的实际时长可能略长。
总帧数为 `F + (段数-1) × (F-13)`；自动分段按对齐后的帧数计算，确保帧数预算覆盖输入音频。
返回的 `parameters.num_frames`、`effective_segment_seconds` 和 `continuation_seconds` 分别表示实际帧数、整段秒数和续接新增秒数；`estimated_video_seconds` 为总帧数预算对应的秒数，实际成片也受音频长度影响。

常驻和隔离模式、单人和多人均使用此参数；修改秒数无需重新加载模型，但已开启 DiT/VAE 编译时，不同帧数可能触发首次编译。此功能不改变采样步数、帧率和 13 帧续接重叠。
加长单段不保证加速，在 H20 上的显存、耗时和画质需要实测；建议先测试 1–2 段。
部署时需同步更新两个 `run_demo_avatar_*_audio_to_video.py`、`longcat_video/avatar_duration.py` 和 `api_service/`，然后重启服务；此前的 v6 ZIP 不包含本功能。

## 5. 状态、日志、下载、取消

```bash
# 查看最近任务
curl -sS http://127.0.0.1:11536/v1/generations | jq

# 查询状态
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID" | jq

# 查询最后 100 行日志
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID/logs?tail=100"

# 下载最终 MP4（任务成功之后）
curl -fL "http://127.0.0.1:11536/v1/generations/$JOB_ID/video" \
  -o "${JOB_ID}.mp4"

# 列出全部生成视频
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID/videos" | jq

# 取消任务
curl -sS -X POST "http://127.0.0.1:11536/v1/generations/$JOB_ID/cancel" | jq

# 删除任务（排队任务也可直接删除；运行中须先取消并等到终态）
curl -sS -X DELETE "http://127.0.0.1:11536/v1/generations/$JOB_ID" | jq
```

任务进度从官方进程 stdout/stderr 的 `Generating segment N/M`、`Denoising: XX%|...| N/8` 中解析。API **每一步实时写入 SQLite、每一步打印到 API 控制台/systemd 日志**，同时保存原始字节流和完整 Traceback。`progress` 是整个任务的估算进度；`denoising_step/denoising_steps_total/denoising_percent` 是当前段的真实去噪步数。加载阶段和 VAE 编码阶段仍没有精确百分比。文件存储在 `api_data/jobs/<uuid>/`。

## 6. 生成参数

| 字段 | 默认值 | 作用 |
|---|---|---|
| `mode` | `ai2v` | `ai2v`, `at2v`, `multi_ai2v` |
| `prompt` | 必填 | 英文/中文提示词，最长 5000 字符 |
| `image` | 根据模式必填 | JPG / PNG / WebP |
| `audio_person1` | 必填，双人可仅 person2 | MP3 / WAV / FLAC / M4A / OGG / AAC |
| `audio_person2` | 不传 | 多人物模式专用 |
| `audio_type` | `para` | 多人 `para` 或 `add` |
| `bbox` | 不传 | 多人坐标 JSON |
| `resolution` | `480p` | `480p` 或 `720p`（720p 尚未在当前 H20 上实测） |
| `num_segments` | `1` | 手动段数为 1–240，且不得超过 `LONGCAT_MAX_SEGMENTS` |
| `segment_seconds` | 不传，使用 93 帧 | 每任务统一的整段秒数，包含重叠区；4～15（含边界，支持小数），向上对齐到 `4n+1` 帧 |
| `auto_segments` | `false` | 输入参数先通过校验，再按音频长度覆盖段数；计算结果不得超过 `LONGCAT_MAX_SEGMENTS` |
| `save_every_segment` | `false` | 输出累计视频文件 |
| `use_distill` | `true` | 8 步蒸馏，官方自动覆盖 steps/guidance |
| `mix_steps` | `4` | 前几步 DMD LoRA 混合；蒸馏且取 0 时静态合并 LoRA，仅支持隔离模式 |
| `mix_alpha` | `1.0` | 0 到 1 之间，DMD 权重 |
| `lora_path` | `loraB/lora.safetensors` | 仅允许 loraA/loraB（用于 `mix_steps=0`） |
| `lora_multiplier` | `0.8` | 静态合并 LoRA 乘数 |
| `num_inference_steps` | `50` | 仅非蒸馏模式生效，蒸馏时强制 8 |
| `text_guidance_scale` | `4.0` | 非蒸馏模式有效 |
| `audio_guidance_scale` | `4.0` | 非蒸馏模式有效 |
| `ref_img_index` | `10` | 续接参考帧选择 |
| `mask_frame_range` | `0` | 续接遮罩范围 |
| `use_int8` | 常驻模式跟随启动配置；隔离模式 `false` | 可省略；显式值需与常驻配置一致，需要 base_model_int8 |
| `use_fp8` | 常驻模式跟随启动配置；隔离模式 `false` | 可省略；显式值需与常驻配置一致，需要 Transformer Engine |
| `compile_dit` | 常驻模式跟随启动配置；隔离模式 `false` | 编译 DiT，有首次编译开销；显式值须匹配常驻配置 |
| `compile_vae` | 常驻模式跟随启动配置；隔离模式 `false` | 编译 VAE，有首次编译开销；显式值须匹配常驻配置 |

注意：设置 `use_distill=false` 时，必须同时传 `mix_steps=0`，否则官方代码不允许混合 LoRA。`use_int8` 与 `use_fp8` 不能同时开启。模型随机种子目前与官方脚本相同、固定为 42；上游不提供 `--seed` CLI 参数，本 API **没有虚构 seed 能力**。

## 11. 每一步去噪日志与故障定位

隔离模式合并捕获官方 `torchrun` 的 stdout/stderr；常驻模式在任务推理期间重定向 Python stdout/stderr，
实时解析 tqdm 输出。原生扩展直接写入文件描述符的输出可能仅出现在服务总日志中。
两种模式均逐任务记录：

| 位置 | 用途 |
|---|---|
| `api_data/jobs/$JOB_ID/run.raw.log` | 原样保存官方 tqdm 的 `\r` 回车进度、完整 Traceback，可复现原 CLI 输出 |
| `api_data/jobs/$JOB_ID/run.log` | 带时间戳的文本日志，每个去噪步独占一行，附 segment、耗时和 ETA |
| `api_data/api_server.log` / 前台终端 / `journalctl` | 分别对应根管理脚本、前台、systemd 启动方式；同步输出 `run.log` 的逐行记录 |
| SQLite 的任务状态 | `current_segment`、`denoising_step`、`denoising_steps_total`、`denoising_percent` |

**示例（格式示意，数字以实际任务为准）：**

```text
[2026-11-19T10:46:00+08:00] [1234abcd] Generating segment 1/2...
[2026-11-19T10:46:18+08:00] [1234abcd] [segment 1/2] Denoising:  12%|█| 1/8 [00:18<02:06, 18.00s/it]
[2026-11-19T10:46:36+08:00] [1234abcd] [segment 1/2] Denoising:  25%|██| 2/8 [00:36<01:48, 18.00s/it]
...
[2026-11-19T10:48:24+08:00] [1234abcd] [segment 1/2] Denoising: 100%|████| 8/8 [02:24<00:00, 18.00s/it]
```

查询正在运行任务的结构化进度：

```bash
JOB_ID=$(jq -r '.id' /tmp/longcat_job.json)
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID" | jq '{status,current_segment,segments_total,denoising_step,denoising_steps_total,denoising_percent,progress,error}'
```

实时查看日志（每条 EventSource 包含一行，最后发送 `complete`）：

```bash
curl -N "http://127.0.0.1:11536/v1/generations/$JOB_ID/logs/stream"
```

查看末尾 100 行、原始 tqdm 输出：

```bash
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID/logs?tail=100"
curl -sS "http://127.0.0.1:11536/v1/generations/$JOB_ID/logs?raw=true" -o run.raw.log
```

日志 HTTP 接口最多读取末尾 1 MiB；`tail` 限制为 1–2000 行，`raw=true` 返回该字节范围的原始内容。
完整日志需读取服务器上的文件。在服务器上查看日志：

```bash
tail -f "api_data/jobs/$JOB_ID/run.log"
# 根管理脚本启动时查看总日志：
./start.sh logs
# 仅 systemd 部署使用：
journalctl -u longcat-avatar-api -f --no-pager
```

失败时 `error` 返回末尾异常摘要；完整 Python Traceback、CUDA 报错和 NCCL 警告仍保留在 `run.log`/`run.raw.log`。注意原始 tqdm 行使用回车刷新，直接 `cat` 可能只看到最后一帧进度；**优先阅读 `run.log`。**

## API 核查修复与回归测试

- 队列独占锁在数据库初始化及任务恢复之前获取；重复启动服务不会把现有运行任务误标记为失败。
- 图片验证和 ffprobe 音频探测在线程池执行，校验期间仍可响应健康检查、查询和取消请求。
- 双人 bbox 必须完全位于原始图片内；`others` 需要同时提供 person1/person2，非法参数返回 422，不进入推理队列。
- `fa3_compat.py check` 校验磁盘上的真实后端配置，配置不匹配时退出失败，不修改文件。

在项目根目录执行 CPU 回归测试（需要 pytest、httpx 及项目/API 依赖）：

```bash
PYTHONPATH=api_service python -m pytest api_service/tests -q
```

API 部署仍以 Linux 为目标。Windows 会跳过依赖真实 flock、pidfd 和 Linux 子进程信号的集成测试；真实 Linux 回收测试使用无 GPU 的替身 Worker，可验证正常退出及 SIGKILL 回收。H20 模型推理仍需在目标服务器验收。

## FFmpeg 收尾失败诊断

`BrokenPipeError` 表示 FFmpeg 关闭了输入，单凭此错误无法判断编码器、资源或输入文件问题。
编码器现在把原始 stderr 保存在输出目录的 `<视频名>.ffmpeg.log`，失败时同时写入任务日志，
并报告退出码（例如 `exit=-9; SIGKILL`）；没有 stderr 时也保留退出码。
已用真实 FFmpeg 复现另一种情况：音频短于视频帧流时，`-shortest` 正常完成编码并以 0 退出，
Python 继续写帧仍可能断管。此时现在保留已经完成的非空 MP4 并判为成功；退出码非 0 仍报错。
默认限制视频编码线程为 2、音频及滤镜线程为 1，可在服务启动环境设置
`LONGCAT_FFMPEG_THREADS=1` 至 `32` 调整视频编码线程。
RGB 帧流式传输，奇数宽高补齐至偶数；MP4 先写入 `.part` 临时文件，
仅成功退出后发布最终文件。正常异常或取消处理能执行 Python `finally` 时会清理临时文件，并保留已有编码诊断日志；
取消超时触发 SIGKILL、进程崩溃或断电时无法保证执行清理，可能留下 `.part` 文件，API 不会把它列为可下载视频。

这能改善编码资源使用并修复错误被断管异常遮盖的问题；历史失败任务的具体根因仍需结合
原始 FFmpeg 日志或系统日志确认。默认没有逐段保存时，失败进程退出后内存中的帧无法取回。

在服务器原虚拟环境中先运行 CPU 编码自检（约 1 秒视频，不加载 GPU 模型，不提交生成任务）：

```bash
python api_service/check_video_encoding.py
# 可选：使用失败任务的真实输入音频，输出写入独立 encoding_checks 目录。
python api_service/check_video_encoding.py --input-json api_data/jobs/<UUID>/input.json
```

此检查只验证编码链路及音频可读性，不能代替完整的 GPU 长视频验收。

历史 BrokenPipeError 任务如果已经完成全部去噪、保留最终 MP4，可以用
`python api_service/recover_video_job.py <UUID>` 检查音视频轨道、对照输入音频时长、完整解码。
音频轨必须覆盖预期内容；视频轨可包含音频结束后的缓冲尾帧，但不可短于预期内容或超出生成帧数预算。
不会仅因 MP4 容器总时长长于音频就拒绝恢复。
通过后加 `--apply`，脚本会先通过 SQLite backup API 备份数据库，保留原任务状态审计文件，
再把指定的失败任务改为成功。不会重跑模型或修改视频，不需要停止其他任务。
备份写入数据目录 `recovery_backups/`。恢复后可通过任务查询与视频下载 API 获取原任务结果。

## 常驻配置与异常恢复

`LONGCAT_EXECUTION_MODE=resident` 在独立 Worker 中加载一套模型，跨任务复用。精度、蒸馏和编译参数在启动时固定；修改后需要重启。`isolated` 使用逐任务 torchrun。常驻模式取消超时或推理异常可能触发模型重载。API 被强杀后，下次启动会核验持锁进程的命令、用户和数据目录，再尝试回收孤儿 Worker；无法确认身份时拒绝启动。

数据库在重启时保留排队任务，遗留 running/cancelling 任务分别标记 failed/cancelled；不会从中断的去噪步骤续跑。仅支持单 GPU、单并发，不具备多租户隔离或自动过期清理。

ONNX Runtime 所需 NVIDIA 动态库会从当前 Python 环境加入 `LD_LIBRARY_PATH`，音频分离是否使用 CUDA 仍需查看目标机器任务日志。
