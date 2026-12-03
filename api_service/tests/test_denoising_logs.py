"""Exercise native tqdm carriage-return output, SQLite progress and tracebacks."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux process and flock integration')


def _configure_api(monkeypatch, tmp):
    from avatar_api import app as api
    project = tmp / 'project'
    project.mkdir()
    data = project / 'api_data'
    data.mkdir()
    weights = project / 'weights' / 'LongCat-Video-Avatar-1.6'
    weights.mkdir(parents=True)
    for script in ('run_demo_avatar_single_audio_to_video.py', 'run_demo_avatar_multi_audio_to_video.py'):
        (project / script).write_text('# testing')
    monkeypatch.setattr(api, 'CFG', api.Settings(project=project, data_dir=data, execution_mode='isolated'))
    monkeypatch.setattr(api, 'DB_PATH', data / 'jobs.sqlite3')
    monkeypatch.setattr(api, 'WORKER', api.Worker())
    return api, project


def _wav_bytes():
    b = io.BytesIO()
    with wave.open(b, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b'\0\0' * 16000)
    return b.getvalue()


def test_two_segments_carriage_returns_and_status(monkeypatch, tmp_path):
    api, project = _configure_api(monkeypatch, tmp_path)
    fake = project / 'fake_infer.py'
    fake.write_text(r'''
import pathlib, sys, time
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for segment in (1, 2):
    print(f'Generating segment {segment}/2...', flush=True)
    for i in range(9):
        pct = round(i/8*100)
        sys.stderr.write(f'\rDenoising: {pct:3d}%|##########| {i}/8 [00:00<00:00, 1.00it/s]')
        sys.stderr.flush()
        time.sleep(.04)
    sys.stderr.write('\n')
    sys.stderr.flush()
(out/'video_continue_2.mp4').write_bytes(b'fake video')
''')
    monkeypatch.setattr(api, 'build_command', lambda jid, mode, opts: [sys.executable, '-u', str(fake), str(api.job_dir(jid) / 'outputs')])
    with TestClient(api.app) as client:
        job = client.post('/v1/generations', data={'prompt': 'test', 'mode': 'at2v', 'num_segments': '2'},
                          files={'audio_person1': ('voice.wav', io.BytesIO(_wav_bytes()), 'audio/wav')})
        assert job.status_code == 202, job.text
        jid = job.json()['id']
        seen = []
        for _ in range(100):
            s = client.get(f'/v1/generations/{jid}').json()
            seen.append((s['current_segment'], s['denoising_step']))
            if s['status'] in ('succeeded', 'failed'):
                break
            time.sleep(.05)
        assert s['status'] == 'succeeded', s
        assert s['current_segment'] == 2
        assert s['denoising_step'] == 8
        assert s['denoising_steps_total'] == 8
        assert s['denoising_percent'] == 100
        assert s['progress'] == 1
        readable = client.get(f'/v1/generations/{jid}/logs?tail=100').text
        assert 'Generating segment 1/2' in readable
        assert 'Generating segment 2/2' in readable
        assert '[segment 1/2] Denoising:  12%' in readable
        assert '[segment 2/2] Denoising: 100%' in readable
        assert len([x for x in readable.splitlines() if '[segment ' in x and 'Denoising:' in x]) == 18
        raw = client.get(f'/v1/generations/{jid}/logs?raw=true').text
        assert '\rDenoising:' in raw
        assert client.get(f'/v1/generations/{jid}/video').content == b'fake video'
        assert api._log_path(jid, raw=True).exists()


def test_full_traceback_for_failure(monkeypatch, tmp_path):
    api, project = _configure_api(monkeypatch, tmp_path)
    fake = project / 'fake_fail.py'
    fake.write_text('''\
import sys
print('Generating segment 1/1...', flush=True)
sys.stderr.write('\\rDenoising:  12%|#| 1/8 [00:01<00:02]\\n')
raise RuntimeError('FA3 tensor shape mismatch: example')
''')
    monkeypatch.setattr(api, 'build_command', lambda jid, mode, opts: [sys.executable, '-u', str(fake)])
    with TestClient(api.app) as client:
        job = client.post('/v1/generations', data={'prompt': 'test', 'mode': 'at2v'},
                          files={'audio_person1': ('voice.wav', io.BytesIO(_wav_bytes()), 'audio/wav')})
        assert job.status_code == 202, job.text
        jid = job.json()['id']
        for _ in range(100):
            status = client.get(f'/v1/generations/{jid}').json()
            if status['status'] in ('succeeded', 'failed'):
                break
            time.sleep(.05)
        assert status['status'] == 'failed'
        assert status['denoising_step'] == 1
        assert 'FA3 tensor shape mismatch' in status['error']
        logs = client.get(f'/v1/generations/{jid}/logs').text
        assert 'Traceback (most recent call last)' in logs
        assert "RuntimeError: FA3 tensor shape mismatch: example" in logs
