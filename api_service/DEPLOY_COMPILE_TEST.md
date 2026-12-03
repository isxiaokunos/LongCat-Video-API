> 历史补丁记录：以下目录、GPU、端口和压缩包名为示例，描述旧版部署流程；首次安装与当前启动默认值请以[项目首页](../README.md)为准。

# v5：DiT 编译对照测试（2026-11-20）

版本变更和性能记录保留 v5 当时的背景；当前部署请使用 [最新累计包](DEPLOY_CANCEL_FIX.md)，
以下配置操作已按当前工作区根目录 `start.sh` 核对。该脚本已硬编码 FP8=true、compile_dit=true、
compile_vae=false，调用前设置同名环境变量不会覆盖这些赋值。

生产日志已确认 FP8 开启，任务 ec33abe1 为 480p、8 步、2 段；compile_dit=false。
两个段的去噪均值分别为 16.81 和 16.44 秒/步，总耗时 285 秒。
这不是同素材 BF16/FP8 的受控对比，不能由此精确计算量化收益。

当前 FP8 实现仅替换部分 FFN 的 w1/w3，保留 BF16 参数并缓存 FP8 权重，
Attention、w2 和 LoRA 等路径未整体改成 FP8。
日志中的加载显存由 48.45 GiB 增至 55.16 GiB，符合保留参数及新增缓存的实现，
不应把它宣传为全模型 FP8 或显存减半。具体耗时占比仍需 GPU profiling 才能确认。

## v5 的改动与边界

- compile_dit/compile_vae 省略时继承常驻启动配置，避免旧客户端返回 422。
- 显式 false 仍是 false，与常驻配置冲突时拒绝；隔离模式省略时仍默认 false。
- 启动日志增加实际 startup profile，便于区分 FP8、DiT/VAE 编译配置。
- 沿用项目已有 torch.compile 路径，不改模型计算、量化范围、LoRA 或 8 步设置。
- 包内不覆盖根目录 start.sh，不修改依赖、CUDA、权重和数据库。
- 54 passed / 7 skipped（CPU 回归）；没有在本地 H20 验证完整编译推理，
  实际 GPU 编译可能报错、重编译或无提速，本包不承诺性能收益。

## 当前脚本下开启 DiT 编译测试

先按当前部署说明更新 API，无需安装旧 v5 包。等待当前任务结束后停止服务：

```bash
cd /opt/LongCat-Video-API
./start.sh stop
cp -a start.sh "start.sh.before_compile_test.$(date +%Y%m%d_%H%M%S)"
```

在根目录 `start.sh` 中确认 `LONGCAT_RESIDENT_USE_FP8=true`、`LONGCAT_RESIDENT_COMPILE_DIT=true`、
`LONGCAT_RESIDENT_COMPILE_VAE=false`，保留现有 GPU、端口、CUDA_HOME 和缓存目录设置，随后执行
`./start.sh start && ./start.sh status`。这些本就是当前工作区脚本中的值，服务器如有不同应先核对。

启动后查看末尾的启动记录：

```bash
grep -nE 'Startup profile|TE FP8 enabled|Compiling DiT|Model loaded|READY:' \
  api_data/api_server.log | tail -n 15
```

期望最新 startup profile 中 use_fp8=true、compile_dit=true、compile_vae=false。
Compiling DiT 日志表示创建了编译包装器；模型 ready 不代表所有 GPU 图均已编译。
实际编译在第一次遇到真实输入时发生。

## 如何比较

1. 客户端省略精度与编译参数以跟随服务端，复用原任务的同一图片、同一音频、480p 和 2 段。
   保持混合步数 4、混合系数 1.0 等参数相同，不同时修改精度、分辨率和采样参数。
2. 第一次任务包含编译预热，可能明显更慢；保留完整日志，不拿首次总耗时下结论。
3. 再提交相同任务，对比去噪每步耗时与总耗时，并检查画质、口型和音画时长。
   新输入形状或 LoRA 分支可能触发新的图编译；跨任务是否复用也要从实际日志判断。
4. 若预热后仍没有稳定收益，恢复 compile_dit=false，不继续堆叠开关。
   下一步应采集 GPU profiler 数据，定位 Attention、FFN、LoRA 等部分的占比。

此补丁不要求客户端新增 compile_dit 参数，省略它即可继承常驻启动配置。
use_distill 仍须与常驻服务一致。常驻模式一次只使用一种精度与编译配置。

## 关闭编译，保留当前 API 修复

等待任务完成，执行 `./start.sh stop`，将根目录 `start.sh` 中
`export LONGCAT_RESIDENT_COMPILE_DIT=true` 改为 `false`，确认
`LONGCAT_RESIDENT_COMPILE_VAE=false`，然后启动：

```bash
./start.sh start &&
./start.sh status
```

不必卸载依赖或删除编译缓存。当前根脚本硬编码这些开关，仅在调用前传入 false 不会关闭编译。

## 回滚代码

按 [当前部署说明](DEPLOY_CANCEL_FIX.md) 的代码回退步骤操作。代码包不包含根目录 `start.sh`，
关闭编译或恢复之前的脚本配置需要另行编辑/恢复该文件。回退代码不会删除新任务、权重或缓存。
