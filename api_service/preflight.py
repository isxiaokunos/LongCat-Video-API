"""Startup checks; model checks use only Python's standard library (no GPU load)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
BASE = 'LongCat-Video'
AVATAR = 'LongCat-Video-Avatar-1.6'


def enabled(name: str, default: str = 'false') -> bool:
    return os.getenv(name, default).lower() in ('1', 'true', 'yes')


def check_file(path: Path, errors: list[str], *, json_file: bool = False) -> dict:
    try:
        if path.stat().st_size == 0:
            raise ValueError('empty file')
        with path.open('rb') as stream:
            if stream.read(128).startswith(b'version https://git-lfs.github.com/spec/'):
                raise ValueError('Git LFS pointer; actual data missing')
        if json_file:
            data = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                raise ValueError('expected JSON object')
            return data
    except (OSError, ValueError) as exc:
        errors.append(f'{path}: {exc}')
    return {}


def check_component(folder: Path, errors: list[str]) -> None:
    check_file(folder / 'config.json', errors, json_file=True)
    # Prefer the same safetensors formats used by Transformers/Diffusers.
    indexes = sorted(folder.glob('*.safetensors.index.json'))
    if not indexes:
        indexes = sorted(folder.glob('*.bin.index.json'))
    if indexes:
        for index in indexes:
            data = check_file(index, errors, json_file=True)
            mapping = data.get('weight_map')
            if not isinstance(mapping, dict) or not mapping:
                errors.append(f'{index}: missing or empty weight_map')
                continue
            for name in mapping.values():
                if not isinstance(name, str) or Path(name).name != name or '\\' in name:
                    errors.append(f'{index}: invalid shard name')
                    continue
                check_file(folder / name, errors)
    else:
        files = [p for pattern in ('*.safetensors', '*.bin') for p in folder.glob(pattern)]
        # Sharded files without their index cannot be loaded as a complete model.
        files = [p for p in files if '-of-' not in p.name]
        if not files:
            errors.append(f'{folder}: model weights or shard index missing')
        for path in files:
            check_file(path, errors)


def check_weights(project: Path, *, int8: bool = False, distill: bool = True) -> list[str]:
    errors: list[str] = []
    base = project / 'weights' / BASE
    avatar = project / 'weights' / AVATAR
    for folder in (base / 'text_encoder', base / 'vae',
                   avatar / ('base_model_int8' if int8 else 'base_model'),
                   avatar / 'whisper-large-v3'):
        check_component(folder, errors)
    for path in (base / 'tokenizer/tokenizer_config.json',
                 base / 'tokenizer/special_tokens_map.json',
                 avatar / 'scheduler/scheduler_config.json',
                 avatar / 'whisper-large-v3/preprocessor_config.json'):
        check_file(path, errors, json_file=True)
    tokenizer = base / 'tokenizer'
    if not any((tokenizer / n).is_file() for n in ('tokenizer.json', 'spiece.model')):
        errors.append(f'{tokenizer}: tokenizer.json or spiece.model missing')
    else:
        for n in ('tokenizer.json', 'spiece.model'):
            if (tokenizer / n).exists():
                check_file(tokenizer / n, errors)
    check_file(avatar / 'vocal_separator/Kim_Vocal_2.onnx', errors)
    if distill:
        for name in ('loraA', 'loraB'):
            check_file(avatar / name / 'lora.safetensors', errors)
    return errors


def check_runtime() -> list[str]:
    errors = []
    if sys.platform != 'linux':
        errors.append('API inference requires Linux + NVIDIA CUDA; on Windows use a Linux GPU server/WSL2.')
    if sys.version_info < (3, 10):
        errors.append('Python 3.10+ required; Python 3.10 is recommended.')
    for command in ('ffmpeg', 'ffprobe', 'flock', 'curl'):
        if not shutil.which(command):
            errors.append(f'{command} missing; install ffmpeg, util-linux and curl with your system package manager.')
    if shutil.which('ffmpeg'):
        result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True)
        if result.returncode or 'libx264' not in result.stdout:
            errors.append('ffmpeg must include the libx264 encoder.')
    modules = ('torch', 'torchvision', 'torchaudio', 'transformers', 'diffusers', 'accelerate',
               'sentencepiece', 'safetensors', 'fastapi', 'uvicorn', 'multipart', 'PIL',
               'numpy', 'einops', 'ftfy', 'loguru', 'psutil', 'av', 'cv2', 'imageio',
               'imageio_ffmpeg', 'audio_separator', 'onnxruntime', 'librosa', 'soundfile',
               'soxr', 'pyloudnorm', 'scipy', 'skimage', 'sklearn', 'pynvml', 'openai')
    for module in modules:
        if importlib.util.find_spec(module) is None:
            errors.append(f'Python dependency missing: {module}')
    backend = os.getenv('LONGCAT_ATTENTION_BACKEND', 'fa2')
    if backend not in ('fa2', 'fa3'):
        errors.append('LONGCAT_ATTENTION_BACKEND must be fa2 or fa3')
    elif importlib.util.find_spec('flash_attn_interface' if backend == 'fa3' else 'flash_attn') is None:
        errors.append(f'{backend} package missing; see README installation instructions.')
    mode = os.getenv('LONGCAT_EXECUTION_MODE', 'resident')
    if mode not in ('resident', 'isolated'):
        errors.append('LONGCAT_EXECUTION_MODE must be resident or isolated')
    if enabled('LONGCAT_RESIDENT_USE_FP8') and enabled('LONGCAT_RESIDENT_USE_INT8'):
        errors.append('FP8 and INT8 cannot both be enabled.')
    if enabled('LONGCAT_RESIDENT_USE_FP8'):
        if importlib.util.find_spec('transformer_engine') is None:
            errors.append('FP8 requires a compatible NVIDIA Transformer Engine installation.')
    if importlib.util.find_spec('torch') is not None:
        try:
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
                errors.append('No usable CUDA GPU; check NVIDIA driver, CUDA PyTorch and LONGCAT_GPU.')
        except Exception as exc:
            errors.append(f'Cannot initialize PyTorch/CUDA: {exc}')
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--weights-only', action='store_true')
    args = parser.parse_args()
    int8 = enabled('LONGCAT_RESIDENT_USE_INT8')
    errors = check_weights(args.project.resolve(), int8=int8,
                           distill=enabled('LONGCAT_RESIDENT_USE_DISTILL', 'true'))
    if errors:
        print('[ERROR] Model weights missing or incomplete (模型权重缺失或不完整):')
        for error in errors:
            print(f'  - {error}')
        print('Download / 下载模型（文件较大，需要联网及足够磁盘空间）:')
        print('  python -m pip install "huggingface_hub>=0.34,<1.0"')
        print('  python api_service/download_models.py' + (' --int8' if int8 else ''))
        print('Or download from https://huggingface.co/meituan-longcat/' + AVATAR)
    runtime_errors = [] if args.weights_only else check_runtime()
    for error in runtime_errors:
        print(f'[ERROR] {error}')
    if runtime_errors:
        print('See README.md for the complete installation steps; no packages were installed automatically.')
    if errors or runtime_errors:
        return 2
    print('[OK] Model files checked' + ('' if args.weights_only else '; runtime checks passed'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
