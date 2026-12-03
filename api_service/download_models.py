"""Explicitly download API model components from the original Hugging Face repos."""
from __future__ import annotations

import argparse
from pathlib import Path

from preflight import AVATAR, BASE, PROJECT, check_weights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--int8', action='store_true', help='Download INT8 DiT instead of BF16 DiT')
    args = parser.parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print('Install downloader: python -m pip install "huggingface_hub>=0.34,<1.0"')
        return 2
    plans = {
        BASE: ['tokenizer/*', 'text_encoder/*', 'vae/*'],
        AVATAR: [('base_model_int8/*' if args.int8 else 'base_model/*'),
                 'scheduler/*', 'whisper-large-v3/*', 'vocal_separator/*', 'loraA/*', 'loraB/*'],
    }
    try:
        for name, patterns in plans.items():
            print(f'Downloading meituan-longcat/{name} -> weights/{name}', flush=True)
            snapshot_download(repo_id=f'meituan-longcat/{name}',
                              local_dir=args.project.resolve() / 'weights' / name,
                              allow_patterns=patterns)
    except Exception as exc:
        # Do not print URLs/headers or tokens from downloader exceptions.
        print(f'Download failed ({type(exc).__name__}); check network, disk space and Hugging Face access, then rerun.')
        return 2
    errors = check_weights(args.project.resolve(), int8=args.int8)
    for error in errors:
        print('[ERROR]', error)
    if errors:
        return 2
    print('[OK] Downloads complete; model files checked. Run: bash start.sh check')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
