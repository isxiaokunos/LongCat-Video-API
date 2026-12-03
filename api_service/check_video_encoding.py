"""Encode one second of test frames, optionally using a failed job's audio.

Run from the project environment; does not import PyTorch or load any model.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-json', type=Path, help='Use cond_audio from an existing job input.json')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('cpu_video_writer', project / 'longcat_video/video_writer.py')
    writer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writer)
    output_dir = args.output_dir or (Path(os.getenv('LONGCAT_DATA_DIR', str(project / 'api_data'))) /
                                     'encoding_checks' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output_dir.mkdir(parents=True, exist_ok=False)
    if args.input_json:
        data = json.loads(args.input_json.read_text(encoding='utf-8'))
        audio = Path(next(iter(data['cond_audio'].values())))
        if not audio.is_file():
            raise FileNotFoundError(f'Job audio missing: {audio}')
    else:
        audio = output_dir / 'silence.wav'
        with wave.open(str(audio), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b'\0\0' * 16000)
    output = output_dir / 'check.mp4'
    writer.encode_rgb_video(np.zeros((25, 480, 848, 3), dtype=np.uint8), output, audio)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(output)],
                            capture_output=True, check=True)
    streams = json.loads(result.stdout)['streams']
    if not {'audio', 'video'}.issubset({s['codec_type'] for s in streams}):
        raise RuntimeError('Encoded MP4 is missing video or audio')
    print(f'PASS: encoded and probed one second of 848x480 video plus audio: {output}')
    print('CPU encoding check only; GPU inference and sustained long-video encoding still need verification.')


if __name__ == '__main__':
    main()
