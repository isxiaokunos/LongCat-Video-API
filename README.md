# LongCat-Video-API

基于 [Meituan LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) 的非官方 Avatar 1.6 API 封装。支持单人/双人音频驱动视频、异步队列、常驻模型、任务查询/取消、实时日志、视频下载和每段 4～15 秒配置。保留上游推理源码、示例素材与 MIT 许可证；[上游说明](README_UPSTREAM.md) 包含原模型的完整介绍。

## 运行条件

- **Linux + NVIDIA CUDA GPU**，推荐 Python 3.10、PyTorch 2.6.0 + CUDA 12.4；Windows 本机不支持该服务的 Linux 进程锁/生命周期管理，可用 Linux GPU 服务器或配置好 CUDA 的 WSL2。
- 大显存 GPU：历史开发环境使用 96 GB H20；实际显存需求随分辨率、时长和精度变化，本项目未保证消费级显卡可运行。
- 系统需有 NVIDIA 驱动、`ffmpeg`（包含 libx264）、`ffprobe`、`curl`、`flock`。构建 FlashAttention 需匹配的 CUDA toolkit、编译器和构建工具。
- GitHub 仓库不含模型权重。下载权重需要联网及足够磁盘空间，具体大小以 Hugging Face 为准。下载器仅下载 Avatar API 所需共享组件和选定精度的 DiT，不下载基础文生视频 DiT。

## 首次安装

以下在 Linux 服务器执行。系统软件安装以 Debian/Ubuntu 为例：

```bash
sudo apt-get update
sudo apt-get install -y git python3-venv python3-dev build-essential ffmpeg curl util-linux libsndfile1

git clone https://github.com/isxiaokunos/LongCat-Video-API.git
cd LongCat-Video-API
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install packaging ninja psutil
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r requirements_api_runtime.txt
python -m pip check
```

如果系统没有 `python3.10`，请先安装 Python 3.10 与对应 venv/dev 包，或创建等价的 Conda 环境。已安装依赖的用户可激活原环境，或在本地配置中设置 `LONGCAT_VENV`，无需重复创建 `.venv`。

## 下载与检查模型

```bash
# 显式下载，不会在启动时静默下载大模型；中断后可再次运行。
python api_service/download_models.py
# 只检查模型，不要求本机具备 GPU，适用于提前准备权重。
python api_service/preflight.py --weights-only
```

来源：[LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video/tree/main)、[Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6/tree/main)。下载后目录为：

```text
weights/
  LongCat-Video/{tokenizer,text_encoder,vae}/
  LongCat-Video-Avatar-1.6/
    base_model/                 # 使用 INT8 时替换为 base_model_int8/
    scheduler/
    whisper-large-v3/
    vocal_separator/Kim_Vocal_2.onnx
    loraA/lora.safetensors
    loraB/lora.safetensors
```

启动前会检查配置文件、权重/索引、索引引用的每个分片、Whisper、人声分离模型和 LoRA；空文件、未下载的 Git LFS 指针也会报错。缺少文件时显示路径和下载命令，并以非零状态退出。文件存在性检查不代替权重内容的完整哈希校验。

## 配置与启动

```bash
cp longcat.local.example.sh longcat.local.sh
# 根据服务器修改 longcat.local.sh 中的 GPU、端口等配置
bash start.sh check       # 检查模型、依赖、CUDA、FFmpeg 和 Attention 后端
bash start.sh start       # 也可直接 bash start.sh，默认执行 start
bash start.sh status
bash start.sh logs
bash start.sh stop
# bash start.sh restart
```

脚本自动定位项目目录，自动使用项目 `.venv` 或已激活的 Python 环境。`longcat.local.sh` 仅保存在本地，被 Git 忽略；也可直接传入环境变量。示例文件中的 export 会覆盖同名外部变量，需要单次覆盖时修改/移除本地相应 export。

| 配置 | 默认值 | 用途 |
|---|---|---|
| `LONGCAT_GPU` | `0` | 单卡物理设备编号 |
| `LONGCAT_PORT` | `11536` | HTTP 端口 |
| `LONGCAT_HOST` | `127.0.0.1` | 监听地址 |
| `LONGCAT_ATTENTION_BACKEND` | `fa2` | 可选 `fa3`，需先安装相应包 |
| `LONGCAT_EXECUTION_MODE` | `resident` | 常驻复用模型；`isolated` 逐任务加载 |
| `LONGCAT_RESIDENT_USE_DISTILL` | `true` | 蒸馏 8 步 |
| `LONGCAT_RESIDENT_USE_INT8` / `USE_FP8` | `false` | 可选精度，二者不能同时开启 |
| `LONGCAT_RESIDENT_COMPILE_DIT` / `COMPILE_VAE` | `false` | 可选编译优化 |
| `LONGCAT_VENV` | 自动选择 | 外部虚拟环境的绝对路径 |
| `LONGCAT_DATA_DIR` | `项目/api_data` | 上传文件、任务数据库、日志与输出 |

默认无 API Key，监听本机地址。需要从其他机器访问时，显式设置 `LONGCAT_HOST=0.0.0.0`，并在反向代理/网络层设置访问控制。

```bash
curl -fsS http://127.0.0.1:11536/healthz
# 常驻模式应确认 model_loaded=true
# Swagger: http://127.0.0.1:11536/docs
```

接口示例、参数和日志说明见 [API 文档](api_service/README.md)。首次加载超过管理脚本的等待窗口时，脚本会报告尚未就绪，服务可能仍在加载；继续查看 status/logs。模型加载不是生成实测，首次部署需完成一次真实生成验证。

## 可选优化

- INT8：先 `python api_service/download_models.py --int8`，再配置 `LONGCAT_RESIDENT_USE_INT8=true`。常驻服务启动时使用该精度；隔离模式请求也需显式传入对应精度参数。
- FP8：需要兼容 GPU、CUDA 和 NVIDIA Transformer Engine；安装匹配的 `transformer-engine[pytorch]` 后再开启 `LONGCAT_RESIDENT_USE_FP8=true`，该项不作为基础安装的必备条件。
- FA3：安装与你的 CUDA/PyTorch 匹配的 FlashAttention 3，确认能 `import flash_attn_interface`，再设置 `LONGCAT_ATTENTION_BACKEND=fa3`。启动器会应用幂等兼容补丁并保存备份。
- 运行其他原生文生视频/图生视频 demo：需按 [上游说明](README_UPSTREAM.md) 额外下载完整基础模型及依赖。

## 验证与边界

```bash
python -m pip install -r requirements_test.txt
PYTHONPATH=.:api_service python -m pytest api_service/tests -q
```

仓库提供 Linux CPU 回归测试工作流，测试队列、取消、参数、视频编码及启动前检查；CPU 测试不代表真实 CUDA 推理通过。本次发布在 Windows 完成 CPU 回归与 Bash 语法检查，Linux 专属进程集成用例在 Windows 跳过，目标 GPU 端到端生成尚待部署环境验证。

当前是单机单 GPU、单推理并发服务；中断任务不能从去噪断点恢复。原有部署补丁记录 `api_service/DEPLOY_*.md` 仅供历史排障参考，首次部署以本页为准。

## 来源与许可证

原项目版权归 Meituan 及原贡献者所有；本仓库提供 API 封装与启动改进，并非官方发布。保留 [MIT LICENSE](LICENSE)。为避免发布旧本地提交中的个人邮箱或服务器信息，初始发布采用脱敏后的源码快照，不携带本地提交历史。
