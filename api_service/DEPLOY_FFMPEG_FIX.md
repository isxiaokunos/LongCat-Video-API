> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# FFmpeg 正常断管修复 v2 与历史结果恢复（2026-11-19）

此文保留当时的编码补丁及任务恢复记录。当前升级请使用 [当前累计包部署说明](DEPLOY_CANCEL_FIX.md)，
执行下方旧包替换命令会安装历史代码；视频恢复工具仍可用于满足条件的失败任务。
正常异常或取消处理可执行 Python 清理；SIGKILL、进程崩溃或断电后可能残留 `.part` 文件。

已知失败位置为 `save_video_ffmpeg()` 向 FFmpeg 写入帧，20 段去噪已完成。
旧版本未捕获子进程 stderr 和退出码。已经用真实 FFmpeg 复现音频先结束、`-shortest` 正常退出 0、
Python 继续写帧断管的误报场景。v2 对退出 0 且非空 MP4 的正常断管判成功，退出非 0 仍判失败。
本补丁还保留原始编码日志及退出码、限制编码线程、原子发布 MP4；不改变模型推理。
Windows 实际 FFmpeg 音视频编码、正常断管、错误路径和历史数据库恢复验证通过，API 回归 33 passed / 6 skipped。
Linux FFmpeg 4.4 与 H20 完整长视频仍需生产机器验收。

## 本地上传

在 Windows PowerShell 执行，将主机名替换成实际地址：

```powershell
scp "C:\path\LongCat-Video-API\longcat_ffmpeg_fix_v2_20261119.zip" root@服务器IP:/tmp/
```

## 服务器更新

等待进行中任务完成后执行；`stop` 会中断尚未完成的任务。以下命令串联，失败即停。
备份只包含程序代码，写入 old 目录，不包含模型权重、任务数据或日志。

```bash
cd /opt/LongCat-Video-API
./start.sh stop &&
backup="old/ffmpeg_before_$(date +%Y%m%d_%H%M%S)" &&
mkdir -p "$backup" &&
cp -a longcat_video api_service "$backup/" &&
unzip -o /tmp/longcat_ffmpeg_fix_v2_20261119.zip &&
/opt/longcat-venv/bin/python api_service/check_video_encoding.py &&
./start.sh start
./start.sh status
```

自检只加载 NumPy，调用 FFmpeg 与 ffprobe，不加载模型或提交 GPU 任务。
通过后还可以使用失败任务的音频做同样的 1 秒编码验证：

```bash
/opt/longcat-venv/bin/python api_service/check_video_encoding.py \
  --input-json api_data/jobs/00000000-0000-4000-8000-000000000001/input.json
```

自检输出和 `.ffmpeg.log` 位于 `api_data/encoding_checks/<时间>/`。
若失败，先查看输出指向的 `.ffmpeg.log` 与退出码，不必重跑 51 分钟任务。
自检通过后先做 1—2 段的完整 GPU 任务，再验证完整长视频。
真实任务的诊断位于 `api_data/jobs/<任务ID>/outputs/*.ffmpeg.log`，错误也写入 `run.log`。
默认 `LONGCAT_FFMPEG_THREADS=2`；如需更改，设置启动环境后重启。

## 历史结果与回滚

原失败任务已终止，默认 `save_every_segment=false` 未保存的帧不能从已退出进程恢复。
但正常断管可能已经保存了完整 MP4，不能仅依据 failed 状态认定结果丢失。
先保留任务目录，不要直接删除历史任务。

不需要停止服务即可验证并恢复这个历史任务（只处理明确 BrokenPipeError 且全部去噪完成的任务）：

```bash
/opt/longcat-venv/bin/python api_service/recover_video_job.py \
  00000000-0000-4000-8000-000000000001 --apply
```

先验证完整解码、音视频轨道、音频与视频时长；分别验证音频覆盖预期内容、视频不短于内容且不超出
模型生成的帧数预算，允许音频结束后的缓冲尾帧，不要求容器总时长等于源音频。
通过后通过 SQLite backup API 备份数据库并保留
原状态审计 JSON，再只修改这一条任务为成功。任何检查失败都拒绝修改数据库，不修改现有视频。
备份位于 `api_data/recovery_backups/`。之后可通过 API 重新查询原任务并下载视频。
只想验证、不改状态时去掉 `--apply`。

若需回滚，在同一 shell 中（或把 backup 指向上面实际备份目录）执行：

```bash
./start.sh stop &&
cp -a "$backup/longcat_video/." longcat_video/ &&
cp -a "$backup/api_service/." api_service/ &&
./start.sh start
```

回滚恢复旧文件；新增但未被旧代码引用的辅助文件可保留，不影响旧版本运行。
