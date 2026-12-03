> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# v6 取消流程修复与文档同步版部署（2026-11-20）

文档同步版与原 v6 程序代码相同；已部署原 v6 时，本次仅更新文档，不需要重新安装依赖。
原 v6 ZIP 与校验文件保持不变；以下使用新的文档同步版包。

包名：`longcat_api_latest_20261120_v6_docs1.zip`。这是累计程序包，包含完整 `api_service/`
以及此前视频编码修复的 `longcat_video/video_writer.py` 和
`longcat_video/audio_process/torch_utils.py`。
不包含根目录 `start.sh`、权重、任务数据库、上传文件和运行日志；服务器已有配置继续生效。
依赖清单未改变，无需重新安装 PyTorch 或 API 依赖。

## 上传与替换

本地 PowerShell（将服务器地址替换为实际地址）：

```powershell
scp "C:\path\LongCat-Video-API\longcat_api_latest_20261120_v6_docs1.zip" "C:\path\LongCat-Video-API\longcat_api_latest_20261120_v6_docs1.zip.sha256" root@服务器IP:/tmp/
```

先等待需要保留的当前生成任务完成。停止服务会中断正在运行的生成；排队任务会保留。
在服务器 Bash 中执行以下整段命令；任何一步失败，后续步骤停止：

```bash
(
  set -euo pipefail
  cd /tmp
  sha256sum -c longcat_api_latest_20261120_v6_docs1.zip.sha256
  cd /opt/LongCat-Video-API
  ./start.sh stop
  backup="old/before_v6_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$backup/longcat_video/audio_process"
  cp -a api_service "$backup/"
  cp -a longcat_video/video_writer.py "$backup/longcat_video/"
  cp -a longcat_video/audio_process/torch_utils.py "$backup/longcat_video/audio_process/"
  printf 'Backup: %s\n' "$backup"
  unzip -o /tmp/longcat_api_latest_20261120_v6_docs1.zip
  chmod +x api_service/start_api.sh
  /opt/longcat-venv/bin/python -m py_compile \
    api_service/avatar_api/app.py api_service/avatar_api/resident_worker.py
  /opt/longcat-venv/bin/python api_service/check_video_encoding.py
  export LONGCAT_CANCEL_TIMEOUT_SECONDS=30
  ./start.sh start
  ./start.sh status
)
```

根目录 `start.sh` 会继续使用服务器现有端口、GPU、FP8 和编译配置。
当前工作区根脚本固定 GPU=6、端口=11434、resident、FP8=true、compile_dit=true、compile_vae=false；
服务器根脚本若已自行调整，以服务器文件为准。这些硬编码值优先于外部传入的同名环境变量。
`start.sh start` 等待常驻模型就绪；若加载超过等待时间，检查 `./start.sh logs` 和
`./start.sh status`，确认 `model_loaded=true` 后再验收。
`LONGCAT_CANCEL_TIMEOUT_SECONDS` 默认就是 30 秒；如需长期采用其他值，
在服务器自己的 `start.sh` 中增加对应 export 后重启。

## 修复行为与验证范围

- 取消命令绑定 Worker PID 与任务 ID，旧信号不会中断下一项任务。
- 取消与完成采用 SQLite 写事务互斥；取消先提交时最终状态为 `cancelled`，完成先提交时取消返回 409。
- 取消超过配置期限仍未完成时，API 强制终止自己创建的该 Worker，确认退出后收尾任务并启动新 Worker。
- 超时处理重新核验任务状态，已结束的取消请求不会终止后续任务；排队任务、日志及部分输出保留。

取消期限从管理进程首次观察到取消状态开始计时，检查间隔约 0.4 秒，数据库锁等待等可能增加延迟。
这不是整个生成任务的执行时长上限。SIGKILL 无法执行 Python 清理逻辑，可能保留 `.part` 临时视频，
此类文件不会通过 API 列为可下载视频。

v6 程序代码最近一次完整 CPU 回归：60 passed / 8 skipped。文档同步版未改程序代码；Windows 跳过真实 Linux
信号、进程锁相关集成测试。真实 H20 推理需要在目标服务器验证连续任务及取消后的下一任务。

## 回退代码

将 `backup` 改成上方打印的实际备份目录，执行：

```bash
(
  set -euo pipefail
  cd /opt/LongCat-Video-API
  backup="old/before_v6_替换为实际时间"
  test -f "$backup/api_service/avatar_api/app.py"
  ./start.sh stop
  cp -a "$backup/api_service/." api_service/
  cp -a "$backup/longcat_video/." longcat_video/
  ./start.sh start
  ./start.sh status
)
```

回退仅恢复代码，不覆盖数据库或任务文件。
