"""Validate an existing failed job's MP4 and optionally restore its success status.

Does not load models, submit jobs, regenerate frames, or modify video files.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams',
                             '-of', 'json', str(path)], capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError('ffprobe failed: ' + result.stderr.decode('utf-8', 'replace')[-2000:])
    return json.loads(result.stdout)


def duration(info):
    value = float(info['format']['duration'])
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError('Invalid media duration')
    return value


def validate_durations(info, audio_lengths, row):
    streams = info.get('streams', [])
    lengths = {}
    for kind in ('video', 'audio'):
        stream = next((s for s in streams if s.get('codec_type') == kind), None)
        if stream is None:
            raise RuntimeError('MP4 must contain both video and audio')
        try:
            value = float(stream['duration'])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f'Missing or invalid {kind} track duration') from exc
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f'Invalid {kind} track duration')
        lengths[kind] = value
    if not audio_lengths:
        raise RuntimeError('No source audio to verify expected duration')
    options = json.loads(row['params_json']) if 'params_json' in row.keys() else {}
    num_frames = options.get('num_frames', 93)
    generated = (num_frames + (row['num_segments'] - 1) * (num_frames - 13)) / 25
    # Multi-person demos pad the merged audio to at least the generated duration.
    expected = generated if row['mode'] == 'multi_ai2v' else min(generated, max(audio_lengths))
    tolerance = 0.75
    if abs(lengths['audio'] - expected) > tolerance:
        raise RuntimeError(f"Audio duration mismatch: audio={lengths['audio']:.3f}s, expected={expected:.3f}s")
    # Older FFmpeg -shortest may finish buffered video frames after audio EOF.
    # Permit that tail only within the generated frame budget. Shortened audio
    # or video must still fail; a larger container duration alone is not damage.
    if not expected - tolerance <= lengths['video'] <= generated + tolerance:
        raise RuntimeError(f"Video duration mismatch: video={lengths['video']:.3f}s, "
                           f'expected coverage={expected:.3f}..{generated:.3f}s')
    actual = duration(info)
    if actual < max(lengths.values()) - tolerance or actual > generated + tolerance:
        raise RuntimeError(f'Container duration mismatch: MP4={actual:.3f}s, generated={generated:.3f}s')
    return {'actual_seconds': actual, 'video_seconds': lengths['video'],
            'audio_seconds': lengths['audio'], 'expected_content_seconds': expected,
            'generated_seconds': generated}


def validate_video(job_dir, row):
    if row['status'] != 'failed' or 'BrokenPipeError' not in (row['error'] or ''):
        raise RuntimeError('Only failed BrokenPipeError jobs can be recovered by this tool')
    if (row['current_segment'] != row['num_segments'] or row['denoising_steps_total'] <= 0
            or row['denoising_step'] != row['denoising_steps_total']):
        raise RuntimeError('All segments must have finished denoising before recovery')
    name = (f"video_continue_{row['num_segments']}.mp4" if row['num_segments'] > 1 else
            'at2v_demo_1.mp4' if row['mode'] == 'at2v' else 'ai2v_demo_1.mp4')
    video = job_dir / 'outputs' / name
    if video.is_symlink() or not video.is_file():
        raise RuntimeError('Expected final MP4 is missing or is a symlink')
    before = video.stat()
    info = probe(video)
    inputs = json.loads((job_dir / 'input.json').read_text(encoding='utf-8'))
    audio_lengths = [duration(probe(Path(p))) for p in inputs['cond_audio'].values()]
    report = validate_durations(info, audio_lengths, row)
    # Decode every video and audio packet. Metadata alone cannot prove integrity.
    result = subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', '-xerror', '-nostdin',
                             '-threads', '1', '-i', str(video), '-map', '0:v:0', '-map', '0:a:0',
                             '-threads:v', '1', '-threads:a', '1', '-f', 'null', '-'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
    if result.returncode:
        raise RuntimeError('Full decode failed: ' + result.stderr.decode('utf-8', 'replace')[-2000:])
    after = video.stat()
    signature = (before.st_ino, before.st_size, before.st_mtime_ns)
    if signature != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Video changed during validation; refusing recovery')
    return video, signature, report


def recover(data_dir, job_id, *, apply=False):
    if not re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', job_id):
        raise ValueError('Expected a UUID job ID')
    data_dir = Path(data_dir).resolve(strict=True)
    job_dir = data_dir / 'jobs' / job_id
    if job_dir.resolve() != job_dir:
        raise RuntimeError('Refusing symlinked job directory')
    database = data_dir / 'jobs.sqlite3'
    with closing(sqlite3.connect(database.as_uri() + '?mode=rw', uri=True, timeout=30)) as con:
        con.row_factory = sqlite3.Row
        row = con.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        if row is None:
            raise RuntimeError('Job not found')
        video, signature, report = validate_video(job_dir, row)
        print(f'VALID: {video}; {report}', flush=True)
        if not apply:
            print('Validation only. Add --apply to back up SQLite and restore this job to succeeded.')
            return report
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        backups = data_dir / 'recovery_backups'
        backups.mkdir(exist_ok=True)
        backup = backups / f'{job_id}_{stamp}.sqlite3'
        with closing(sqlite3.connect(backup)) as target:
            con.backup(target)
        con.execute('BEGIN IMMEDIATE')
        current = con.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        if current is None or dict(current) != dict(row):
            raise RuntimeError('Job changed during validation; refusing recovery')
        stat = video.stat()
        if signature != (stat.st_ino, stat.st_size, stat.st_mtime_ns):
            raise RuntimeError('Video changed after validation; refusing recovery')
        audit = backups / f'{job_id}_{stamp}.json'
        audit.write_text(json.dumps({'previous_job': dict(row), 'video': str(video),
                                     'validation': report, 'database_backup': str(backup)},
                                    ensure_ascii=False, indent=2), encoding='utf-8')
        con.execute("UPDATE jobs SET status='succeeded', error=NULL, return_code=0, progress=1, pid=NULL "
                    "WHERE id=? AND status='failed'", (job_id,))
        con.commit()
        print(f'RECOVERED: {job_id}; database backup: {backup}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_id')
    parser.add_argument('--data-dir', type=Path,
                        default=Path(os.getenv('LONGCAT_DATA_DIR', str(Path(__file__).resolve().parents[1] / 'api_data'))))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    try:
        recover(args.data_dir, args.job_id, apply=args.apply)
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f'Recovery refused: {exc}\n')


if __name__ == '__main__':
    main()
