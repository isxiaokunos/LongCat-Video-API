> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# 最新补丁 v7：每段秒数参数（2026-12-02）

当前最新包为 `longcat_api_20261202_v7_segment_seconds.zip`，基于当前 v6 代码累计打包。
新增 `segment_seconds`：4～15 秒（含边界，支持小数），省略仍为原默认 93 帧。
同步更新单人/多人、常驻/隔离生成、自动分段、预计时长与成片恢复核验。
备份原文件、替换、验收和回退命令见 [v7 部署说明](DEPLOY_SEGMENT_SECONDS.md)。
保留服务器现有根目录 `start.sh`、权重、数据库和任务目录，无新增依赖。
打包前完整 CPU 回归：102 项通过、8 项跳过；H20 长段显存、耗时和画质需在服务器验证。

## 历史补丁 v6 文档同步版（2026-11-20）

当时包为 `longcat_api_latest_20261120_v6_docs1.zip`，累计包含 v5 修复及 v6 取消修复。
与原 v6 的程序代码相同，本次统一 README、运行配置及部署文档。原 v6 ZIP 和校验文件保持原样。
修复常驻 Worker 延迟取消信号误伤下一任务、完成状态覆盖已接受取消、取消无响应缺少超时回收三个问题。
完整替换命令、校验和回退步骤见 [取消流程修复部署说明](DEPLOY_CANCEL_FIX.md)。
保留服务器根目录 `start.sh` 以及 GPU、端口、FP8 和编译配置。
CPU 回归测试：60 passed / 8 skipped；Linux 锁、信号及真实 GPU 推理需在目标环境验收。

以下 v5/v4/v3 为历史版本操作记录，其中的旧包替换命令会安装旧代码。
当前升级请使用上面的部署说明；历史任务清理命令仅用于明确需要清理的指定任务。

## 历史补丁 v5

包名为 `longcat_api_latest_20261120_v5.zip`，累计包含 v4 修复。
新增省略编译参数时继承常驻启动配置，以便旧客户端测试 DiT 编译。
当前配置及编译对照步骤见 [DiT 编译对照测试](DEPLOY_COMPILE_TEST.md)。API 默认不启用编译，但当前工作区根目录 `start.sh` 明确开启 DiT 编译。

## 历史补丁 v4

历史包名为 `longcat_api_latest_20261120_v4.zip`。当时的更新步骤见
[可选精度部署说明](DEPLOY_FP8_OPTIONAL.md)。v4 修复省略精度参数在常驻 FP8 模式下返回 422 的问题。

以下保留 v3 历史操作记录；已经完成失败任务清理时，不需要重复执行。

## 历史累计补丁 v3（2026-11-19）

包名：`longcat_api_latest_20261119_v3.zip`。解压到项目根目录。
包含完整 api_service 源码、测试、依赖清单和运维脚本，以及
`longcat_video/audio_process/torch_utils.py`、`longcat_video/video_writer.py`。
合并此前 API 队列锁及旧 Worker 回收、媒体校验、FA3 配置校验、FFmpeg 正常断管处理、
逐轨道视频恢复校验，并新增失败任务归档清理。
不含权重、真实任务数据、运行日志或旧归档；保留服务器现有根目录 start.sh 配置。
仅包含本项目 API 服务与视频编码修复文件。

## 上传

本地 PowerShell：

```powershell
scp "C:\path\LongCat-Video-API\longcat_api_latest_20261119_v3.zip" root@服务器IP:/tmp/
```

## 更新并清理指定的两个失败任务

等待当前生成任务完成后执行。停止服务会中断正在生成的任务；清理脚本自身会检查
API 和 GPU Worker 的锁均已释放。只清理下面明确指定且仍为 failed 的两个任务，
不会清理已经恢复成功的 be52dcbd 任务。缺失记录会跳过，已成功或正在运行的记录会拒绝清理。

```bash
cd /opt/LongCat-Video-API
./start.sh stop &&
backup="old/before_v3_$(date +%Y%m%d_%H%M%S)" &&
mkdir -p "$backup" &&
cp -a api_service longcat_video "$backup/" &&
unzip -o /tmp/longcat_api_latest_20261119_v3.zip &&
/opt/longcat-venv/bin/python api_service/cleanup_failed_jobs.py \
  00000000-0000-4000-8000-000000000001 \
  00000000-0000-4000-8000-000000000002 --apply &&
/opt/longcat-venv/bin/python api_service/check_video_encoding.py &&
./start.sh start
./start.sh status
```

脚本会先使用 SQLite backup API 备份数据库，把任务目录完整移动到
`old/failed_jobs_<UTC时间>/jobs/<任务ID>/`，然后删除这两条任务记录。
输入、日志、video_continue_2.mp4 等部分视频都会保留在归档中，不直接删除文件。
归档目录还包含 `jobs_before_cleanup.sqlite3` 和记录原始行的 `manifest.json`。
移动失败时回滚本批记录删除和已经移动的目录；文件跨分区时拒绝复制删除操作。
预览清理计划时去掉 `--apply`，仍需先停止服务。

命令链任一步失败会停止后续步骤。清理输出会显示归档位置、已清理数量和剩余失败任务数量。

## 客户端历史与已下载视频

清理脚本只处理本服务的任务记录和活动任务目录。
客户端独立保存的历史和已下载视频不会随服务端任务归档而删除，由客户端自行管理。

## 验证与回滚

v3 当时的本地回归：36 passed / 7 skipped。包含真实 FFmpeg 编码、短音频正常断管、逐轨道恢复、
归档后保留部分视频、数据库备份以及移动故障回滚。Windows 跳过 Linux 锁与信号集成测试。
CPU 编码自检不加载模型；生产 GPU 长视频仍需部署后验证。

如只回滚程序代码，在上面同一 shell 中执行（新会话需手动设置实际 backup 目录）：

```bash
./start.sh stop &&
cp -a "$backup/api_service/." api_service/ &&
cp -a "$backup/longcat_video/." longcat_video/ &&
./start.sh start
```

代码回滚不会重新创建已清理的任务。任务原始文件和行保存在独立失败任务归档中；
若后续有新任务，不要用归档数据库整体覆盖当前数据库，以免丢失新记录。
