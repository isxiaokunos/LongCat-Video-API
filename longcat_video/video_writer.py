"""CPU-only FFmpeg writer shared by the Avatar demos and resident API."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import signal
import subprocess
import uuid


def encode_rgb_video(video, output_path, audio_path, *, fps=25, high_quality=False):
    """Stream a contiguous uint8 RGB array without copying the entire video.

    Child stderr goes to disk, not a PIPE: a full stderr pipe must never deadlock
    the frame writer. Publish the MP4 only after FFmpeg successfully closes it.
    """
    frame_count, height, width, channels = video.shape
    if channels != 3 or min(frame_count, height, width) <= 0 or fps <= 0:
        raise ValueError(f"Expected non-empty RGB video and positive fps: {video.shape}, {fps}")
    threads = int(os.getenv('LONGCAT_FFMPEG_THREADS', '2'))
    if not 1 <= threads <= 32:
        raise ValueError('LONGCAT_FFMPEG_THREADS must be between 1 and 32')
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.part')
    log_path = output.with_suffix('.ffmpeg.log')
    video_options = ['-c:v', 'libx264', '-crf', '0' if high_quality else '16',
                     '-preset', 'veryslow' if high_quality else 'medium']
    command = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
        '-filter_threads', '1',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-video_size', f'{width}x{height}', '-framerate', str(fps),
        '-i', 'pipe:0', '-threads', '1', '-i', str(audio_path),
        '-t', f'{frame_count / fps:.9f}',
        '-map', '0:v:0', '-map', '1:a:0',
        *video_options, '-threads:v', str(threads),
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-threads:a', '1', '-shortest',
        '-movflags', '+faststart', '-f', 'mp4', str(partial),
    ]
    print(f'[FFMPEG] Encoding {frame_count} frames {width}x{height}, '
          f'threads={threads}; diagnostics: {log_path}', flush=True)
    try:
        with log_path.open('wb') as diagnostics:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=diagnostics)
            broken = False
            try:
                try:
                    for start in range(0, frame_count, 16):
                        process.stdin.write(memoryview(video[start:start + 16]).cast('B'))
                    process.stdin.close()
                except BrokenPipeError:
                    broken = True
                    with contextlib.suppress(OSError):
                        process.stdin.close()
                try:
                    return_code = process.wait(timeout=30 if broken else None)
                except subprocess.TimeoutExpired:
                    process.kill()
                    return_code = process.wait()
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                with contextlib.suppress(OSError):
                    process.stdin.close()
        # -shortest can finish normally when audio ends before all raw frames
        # arrive. A closed stdin is not a failed encode if FFmpeg exits zero.
        if return_code:
            with log_path.open('rb') as diagnostics:
                diagnostics.seek(0, os.SEEK_END)
                diagnostics.seek(max(0, diagnostics.tell() - 65536))
                detail = diagnostics.read().decode('utf-8', 'replace').strip()
            if detail:
                print('[FFMPEG] stderr:\n' + detail, flush=True)
            reason = ' '.join(detail.splitlines()[-6:]) if detail else 'no stderr output'
            if return_code < 0:
                try:
                    reason = signal.Signals(-return_code).name + '; ' + reason
                except ValueError:
                    pass
            raise RuntimeError(f'FFmpeg failed (exit={return_code}): {reason}; log={log_path}')
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f'FFmpeg produced no MP4; log={log_path}')
        if broken:
            print('[FFMPEG] Input closed early with exit=0 (-shortest); keeping completed MP4', flush=True)
        os.replace(partial, output)
        print(f'[FFMPEG] Saved {output}', flush=True)
    finally:
        with contextlib.suppress(FileNotFoundError):
            partial.unlink()
