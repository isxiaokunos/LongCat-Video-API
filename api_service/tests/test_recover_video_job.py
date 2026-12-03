import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import wave

import pytest


JOB = 'be52dcbd-3a11-4d17-b232-87a27c46a7da'


@pytest.fixture
def recovery(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'recover_video_job.py'
    spec = importlib.util.spec_from_file_location('recover_video_job', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data_dir = tmp_path / 'api_data'
    output = data_dir / 'jobs' / JOB / 'outputs'
    output.mkdir(parents=True)
    with sqlite3.connect(data_dir / 'jobs.sqlite3') as con:
        con.execute('CREATE TABLE jobs(id TEXT PRIMARY KEY, mode TEXT, status TEXT, error TEXT, '
                    'current_segment INTEGER, num_segments INTEGER, denoising_steps_total INTEGER, '
                    'denoising_step INTEGER, return_code INTEGER, progress REAL, pid INTEGER)')
        con.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    (JOB, 'ai2v', 'failed', 'BrokenPipeError: [Errno 32] Broken pipe', 1, 1, 8, 8, 1, .97, None))
        con.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    ('another-job', 'ai2v', 'running', None, 1, 3, 8, 2, None, .1, 42))
    return module, data_dir, output


def rows(data_dir):
    with sqlite3.connect(data_dir / 'jobs.sqlite3') as con:
        return con.execute('SELECT * FROM jobs ORDER BY id').fetchall()


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs FFmpeg')
def test_real_valid_video_recovery_is_targeted_and_backed_up(recovery):
    module, data_dir, output = recovery
    audio = output.parent / 'source.wav'
    with wave.open(str(audio), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b'\0\0' * 16000)
    (output.parent / 'input.json').write_text(json.dumps({'cond_audio': {'person1': str(audio)}}))
    video = output / 'ai2v_demo_1.mp4'
    # Preserve two seconds of video tail after the one-second audio track.
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=64x48:r=25:d=3',
                    '-i', str(audio), '-c:v', 'libx264', '-threads:v', '1', '-c:a', 'aac',
                    '-t', '3', str(video)], capture_output=True, check=True)
    before_rows = rows(data_dir)
    before_video = video.read_bytes()
    module.recover(data_dir, JOB)
    assert rows(data_dir) == before_rows
    assert not (data_dir / 'recovery_backups').exists()
    module.recover(data_dir, JOB, apply=True)
    with sqlite3.connect(data_dir / 'jobs.sqlite3') as con:
        state = con.execute('SELECT status,error,return_code,progress FROM jobs WHERE id=?', (JOB,)).fetchone()
        assert state == ('succeeded', None, 0, 1.0)
        assert con.execute("SELECT status,progress,pid FROM jobs WHERE id='another-job'").fetchone() == ('running', .1, 42)
    backup = next((data_dir / 'recovery_backups').glob('*.sqlite3'))
    with sqlite3.connect(backup) as con:
        assert con.execute('SELECT * FROM jobs ORDER BY id').fetchall() == before_rows
    assert video.read_bytes() == before_video
    assert len(list((data_dir / 'recovery_backups').glob('*.json'))) == 1


def test_partial_denoising_cannot_be_marked_successful(recovery):
    module, data_dir, _ = recovery
    with sqlite3.connect(data_dir / 'jobs.sqlite3') as con:
        con.execute('UPDATE jobs SET denoising_step=7 WHERE id=?', (JOB,))
    before = rows(data_dir)
    with pytest.raises(RuntimeError, match='finished denoising'):
        module.recover(data_dir, JOB, apply=True)
    assert rows(data_dir) == before


@pytest.mark.skipif(not shutil.which('ffprobe'), reason='needs FFmpeg')
def test_broken_mp4_cannot_be_marked_successful(recovery):
    module, data_dir, output = recovery
    (output / 'ai2v_demo_1.mp4').write_bytes(b'incomplete MP4')
    before = rows(data_dir)
    with pytest.raises(RuntimeError, match='ffprobe failed'):
        module.recover(data_dir, JOB, apply=True)
    assert rows(data_dir) == before


@pytest.mark.parametrize('video_seconds,audio_seconds,total_seconds,error', [
    (64.0, 61.536, 64.0, None),  # Audio is complete; buffered video has tail frames.
    (64.0, 30.0, 64.0, 'Audio duration mismatch'),
    (40.0, 61.536, 61.536, 'Video duration mismatch'),
    (80.0, 61.536, 80.0, 'Video duration mismatch'),
])
def test_track_coverage_allows_tail_but_refuses_truncation(recovery, video_seconds, audio_seconds,
                                                        total_seconds, error):
    module, _, _ = recovery
    info = {'format': {'duration': str(total_seconds)},
            'streams': [{'codec_type': 'video', 'duration': str(video_seconds)},
                        {'codec_type': 'audio', 'duration': str(audio_seconds)}]}
    row = {'mode': 'ai2v', 'num_segments': 20}
    if error:
        with pytest.raises(RuntimeError, match=error):
            module.validate_durations(info, [61.536], row)
    else:
        report = module.validate_durations(info, [61.536], row)
        assert report['video_seconds'] == 64
        assert report['audio_seconds'] == 61.536
        assert report['generated_seconds'] == 64.52


def test_recovery_uses_custom_segment_frame_budget(recovery):
    module, _, _ = recovery
    info = {'format': {'duration': '17.32'},
            'streams': [{'codec_type': 'video', 'duration': '17.32'},
                        {'codec_type': 'audio', 'duration': '17.32'}]}
    row = {'mode': 'multi_ai2v', 'num_segments': 3,
           'params_json': json.dumps({'num_frames': 153, 'segment_seconds': 6})}
    assert module.validate_durations(info, [15], row)['generated_seconds'] == 17.32
