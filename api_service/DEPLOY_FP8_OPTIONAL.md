> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# 可选精度补丁 v4（2026-11-20）

此文保留 v4 的历史部署记录。当前安装与回退请使用 [当前部署说明](DEPLOY_CANCEL_FIX.md)，
执行下方旧包命令会安装 v4 代码。当前工作区根目录 `start.sh` 已硬编码开启 FP8；
调整精度需停止服务并编辑根脚本，外部传入的同名变量不会覆盖脚本赋值。

包名 `longcat_api_latest_20261120_v4.zip`，累计包含 v3 全部修复。
本次使省略 `use_fp8/use_int8` 的客户端可以跟随常驻服务的启动精度。
显式选择与启动配置不一致仍返回 422；常驻模式不能逐任务切换精度。
隔离模式省略精度参数时仍为 BF16。解析后的实际布尔值保存到任务参数中。

本包不含根目录 start.sh、权重、任务数据、日志、CUDA Toolkit 或依赖安装命令。
保留生产机器现有 GPU、端口、CUDA_HOME 以及精度启动配置。

## 更新上游 API（当前 422 的直接修复）

将补丁包上传到服务器 /tmp/，等待当前任务结束后执行。
停止服务会中断运行中的任务。

```bash
cd /opt/LongCat-Video-API
./start.sh stop &&
backup="old/before_v4_$(date +%Y%m%d_%H%M%S)" &&
mkdir -p "$backup" &&
cp -a api_service longcat_video "$backup/" &&
unzip -o /tmp/longcat_api_latest_20261120_v4.zip &&
/opt/longcat-venv/bin/python -m compileall -q api_service/avatar_api &&
./start.sh start &&
./start.sh status
```

不需要重新安装依赖、变更数据库或再次清理失败任务。
确认 start.sh 中 FP8 配置已保留，模型日志出现 TE FP8 enabled for FFN w1/w3。
现有客户端不传精度参数即可提交 FP8 任务。

## 客户端参数约定

默认跟随服务端时不传这两个参数；显式指定 BF16、FP8 或 INT8 时传入对应的一对布尔值。
常驻模式下，显式值必须与启动精度一致。客户端界面和部署由各自项目管理。

## 验证和回滚

本地 API：45 passed / 7 skipped。Windows 跳过 Linux 锁与信号集成测试。
这些测试不验证完整 GPU 视频生成或 FP8 画质、速度，部署后仍应验证短视频和长视频。

若需回滚 API，在更新时同一 shell 中执行（新会话先设置实际 backup 目录）：

```bash
./start.sh stop &&
cp -a "$backup/api_service/." api_service/ &&
cp -a "$backup/longcat_video/." longcat_video/ &&
./start.sh start
```

回滚后，省略 use_fp8 的旧客户端在常驻 FP8 模式下会重新返回 422。
