> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# v7：每段 4～15 秒参数部署（2026-12-02）

包名：`longcat_api_20261202_v7_segment_seconds.zip`，校验文件为同名 `.zip.sha256`。
这是基于当前 v6 代码的累计包，包含完整 `api_service/` 源码、测试和文档，以及以下五个文件：

- `run_demo_avatar_single_audio_to_video.py`
- `run_demo_avatar_multi_audio_to_video.py`
- `longcat_video/avatar_duration.py`
- `longcat_video/video_writer.py`
- `longcat_video/audio_process/torch_utils.py`

包内不包含根目录 `start.sh`、权重、数据库、上传素材、输出视频或运行日志。
服务器现有 GPU、端口、常驻模式、FP8 与编译配置继续使用原来的 `start.sh`。
无需安装新依赖。项目路径以下沿用 `/opt/LongCat-Video-API`，虚拟环境沿用 `/opt/longcat-venv`。

## 1. 上传（本地 PowerShell）

将 `root@服务器IP` 换成实际 SSH 用户和地址：

```powershell
scp "C:\path\LongCat-Video-API\longcat_api_20261202_v7_segment_seconds.zip" "C:\path\LongCat-Video-API\longcat_api_20261202_v7_segment_seconds.zip.sha256" root@服务器IP:/tmp/
```

## 2. 停服、备份原文件、替换（服务器 Bash）

先等待需要保留的生成任务完成；停止服务会中断正在生成的任务。以下命令用子 Shell 的 `set -e` 保证备份失败时不继续覆盖。
先校验上传包，再停服。停服成功后，完整备份原 `api_service/`、原 `start.sh` 以及会被覆盖的五个文件；不存在的新增文件跳过。
数据库和任务文件不在替换范围内；这里的回退也只恢复代码。

```bash
(
  set -euo pipefail
  cd /tmp
  sha256sum -c longcat_api_20261202_v7_segment_seconds.zip.sha256
  cd /opt/LongCat-Video-API
  ./start.sh stop

  backup="old/before_v7_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$backup/longcat_video/audio_process"
  cp -a api_service "$backup/"
  cp -a start.sh "$backup/"
  for file in \
    run_demo_avatar_single_audio_to_video.py \
    run_demo_avatar_multi_audio_to_video.py \
    longcat_video/avatar_duration.py \
    longcat_video/video_writer.py \
    longcat_video/audio_process/torch_utils.py; do
    if [ -f "$file" ]; then
      cp -a "$file" "$backup/$file"
    fi
  done
  printf '原文件备份目录（请保存）: %s\n' "$backup"

  unzip -o /tmp/longcat_api_20261202_v7_segment_seconds.zip -d .
  chmod +x api_service/start_api.sh
  /opt/longcat-venv/bin/python -m py_compile \
    api_service/avatar_api/app.py \
    api_service/avatar_api/resident_engine.py \
    api_service/avatar_api/resident_worker.py \
    api_service/recover_video_job.py \
    run_demo_avatar_single_audio_to_video.py \
    run_demo_avatar_multi_audio_to_video.py \
    longcat_video/avatar_duration.py \
    longcat_video/video_writer.py \
    longcat_video/audio_process/torch_utils.py
  /opt/longcat-venv/bin/python api_service/check_video_encoding.py
  ./start.sh start
  ./start.sh status
)
```

打印的备份目录包含升级前原文件，请保留。若替换后的检查失败，服务会保持停止，可按第 4 节回退。
启动过程中查看 `./start.sh logs`；首次模型加载、编译可能较慢，确认 `/healthz` 返回 `model_loaded=true` 后再提交任务。

## 3. 使用与验收

沿用原请求，仅增加可选字段：

```bash
-F 'segment_seconds=6'
```

允许 4～15（含边界，支持小数）；小于 4 或大于 15 返回 HTTP 422。不传保持原来的 93 帧。
这是包含 13 帧续接重叠区的整段时长，按 25 FPS 向上对齐到 `4n+1` 帧。
传 `4` 得到 101 帧（4.04 秒），传 `6` 得到 153 帧（6.12 秒），传 `15` 得到 377 帧（15.08 秒）。
后续每段实际新增秒数为整段时长减去 0.52 秒。
`auto_segments=true` 会按选定帧数计算段数；不传 `auto_segments` 时仍由 `num_segments` 指定段数。

可先检查服务器的接口定义是否已包含新字段（端口按原 `start.sh` 配置调整）：

```bash
curl -fsS http://127.0.0.1:11434/openapi.json | \
  /opt/longcat-venv/bin/python -c 'import json,sys; d=json.load(sys.stdin); fields=[v["properties"]["segment_seconds"] for v in d["components"]["schemas"].values() if "segment_seconds" in v.get("properties", {})]; assert fields, "segment_seconds missing"; print(json.dumps(fields, ensure_ascii=False))'
```

然后用原来能成功生成的请求依次验证：不传参数、传 `4`、传 `15`、传 `3.9` 或 `15.1`。
返回参数中的 `num_frames` 应分别为 93、101、377，越界请求应返回 422。
先用 1 段验证 H20 显存与成片，再使用自动分段；长段速度和画质尚未在 H20 上实测。
打包前完整本地 CPU 回归：102 项通过、8 项跳过；GPU、Linux 进程锁与信号行为仍需目标服务器验收。

## 4. 回退到原代码（服务器 Bash）

先等待需要保留的任务完成，并处理好队列中使用 `segment_seconds` 的任务；旧代码不识别新参数。
将下面 `backup` 改为第 2 节实际打印的备份目录。回退前再次停服，先归档当前代码，再恢复原文件。
原来不存在的新增文件也会移入本次回退归档，不会遗留在运行代码中。

```bash
(
  set -euo pipefail
  cd /opt/LongCat-Video-API
  backup="old/before_v7_替换为实际时间"
  test -f "$backup/api_service/avatar_api/app.py"
  test -f "$backup/run_demo_avatar_single_audio_to_video.py"
  test -f "$backup/run_demo_avatar_multi_audio_to_video.py"
  test -f "$backup/longcat_video/video_writer.py"
  test -f "$backup/longcat_video/audio_process/torch_utils.py"
  ./start.sh stop

  archive="old/v7_code_before_rollback_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$archive/longcat_video/audio_process"
  mv api_service "$archive/"
  cp -a "$backup/api_service" ./
  for file in \
    run_demo_avatar_single_audio_to_video.py \
    run_demo_avatar_multi_audio_to_video.py \
    longcat_video/avatar_duration.py \
    longcat_video/video_writer.py \
    longcat_video/audio_process/torch_utils.py; do
    if [ -f "$file" ]; then
      mv "$file" "$archive/$file"
    fi
    if [ -f "$backup/$file" ]; then
      cp -a "$backup/$file" "$file"
    fi
  done
  ./start.sh start
  ./start.sh status
  printf '已回退；v7 代码归档: %s\n' "$archive"
)
```

回退保留服务器当前 `start.sh`，不覆盖数据库和任务文件。
