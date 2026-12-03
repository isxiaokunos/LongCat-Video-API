"""HTTP/queue integration tests using a fake inference process (no GPU required)."""
from __future__ import annotations

import io
import sys
import tempfile
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux process and flock integration')


def test_fake_inference_api(monkeypatch):
    with tempfile.TemporaryDirectory() as temp:
        project = Path(temp) / 'repo'
        (project / 'weights' / 'LongCat-Video-Avatar-1.6').mkdir(parents=True)
        for name in ('run_demo_avatar_single_audio_to_video.py', 'run_demo_avatar_multi_audio_to_video.py'):
            (project / name).write_text('# mock upstream source\n')
        from avatar_api import app as api
        # Other test modules can import the API during collection. Configure
        # this integration explicitly instead of relying on import order.
        monkeypatch.delenv('LONGCAT_API_KEY', raising=False)
        monkeypatch.setattr(api, 'CFG', api.Settings(
            project=project, data_dir=project / 'api_data', gpu='0', execution_mode='isolated'))
        monkeypatch.setattr(api, 'DB_PATH', project / 'api_data/jobs.sqlite3')
        monkeypatch.setattr(api, 'WORKER', api.Worker())

        fake = project / 'fake_infer.py'
        fake.write_text('''\
import pathlib, sys, time
out=pathlib.Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
print('Generating segment 1/1...',flush=True)
print('Denoising: 100%',flush=True)
time.sleep(0.4)
(out/('at2v_demo_1.mp4' if sys.argv[2]=='at2v' else 'ai2v_demo_1.mp4')).write_bytes(b'fake video bytes')
''')
        monkeypatch.setattr(api, 'build_command', lambda jid,mode,opts: [sys.executable, str(fake), str(api.job_dir(jid)/'outputs'), mode])
        pic = io.BytesIO()
        Image.new('RGB', (64, 64), (120, 50, 50)).save(pic, format='PNG')
        pic.seek(0)
        audio = io.BytesIO()
        with wave.open(audio, 'wb') as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
            wav.writeframes(b'\x00\x00' * 16000)
        audio.seek(0)
        with TestClient(api.app) as client:
            assert client.get('/healthz').status_code == 200
            assert client.get('/v1/models').status_code == 200
            r = client.post('/v1/generations',
                            data={'prompt': 'test', 'mode': 'ai2v'},
                            files={'image': ('image.png', pic, 'image/png'),
                                   'audio_person1': ('audio.wav', audio, 'audio/wav')})
            assert r.status_code == 202, r.text
            jid = r.json()['id']
            for _ in range(60):
                s = client.get(f'/v1/generations/{jid}').json()
                if s['status'] in ('succeeded', 'failed'):
                    break
                time.sleep(0.1)
            assert s['status'] == 'succeeded', s
            assert s['progress'] == 1.0
            assert s['videos'] == ['ai2v_demo_1.mp4']
            assert client.get(f'/v1/generations/{jid}/video').content == b'fake video bytes'
            assert 'Generating segment' in client.get(f'/v1/generations/{jid}/logs').text
            assert client.delete(f'/v1/generations/{jid}').status_code == 200
            assert client.get(f'/v1/generations/{jid}').status_code == 404

            # AT2V must NOT require an image and must produce the official at2v name.
            audio2 = io.BytesIO()
            with wave.open(audio2, 'wb') as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
                wav.writeframes(b'\x00\x00' * 16000)
            audio2.seek(0)
            r2 = client.post('/v1/generations',
                             data={'prompt': 'text avatar', 'mode': 'at2v'},
                             files={'audio_person1': ('audio.wav', audio2, 'audio/wav')})
            assert r2.status_code == 202, r2.text
            jid2 = r2.json()['id']
            for _ in range(60):
                s2 = client.get(f'/v1/generations/{jid2}').json()
                if s2['status'] in ('succeeded', 'failed'):
                    break
                time.sleep(.1)
            assert s2['status'] == 'succeeded', s2
            assert s2['videos'] == ['at2v_demo_1.mp4']

            # Multi-person has two audio streams, bounding boxes, and two audio modes.
            pic3 = io.BytesIO()
            Image.new('RGB', (64, 64), (120, 50, 50)).save(pic3, format='PNG')
            pic3.seek(0)
            wav_bytes = io.BytesIO()
            with wave.open(wav_bytes, 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b'\x00\x00' * 16000)
            sound = wav_bytes.getvalue()
            r3 = client.post('/v1/generations',
                             data={'prompt': 'two people', 'mode': 'multi_ai2v',
                                   'audio_type': 'add', 'auto_segments': 'true',
                                   'bbox': '{"person1":[0,0,64,32],"person2":[0,32,64,64]}'},
                             files={'image': ('image.png', pic3, 'image/png'),
                                    'audio_person1': ('a.wav', io.BytesIO(sound), 'audio/wav'),
                                    'audio_person2': ('b.wav', io.BytesIO(sound), 'audio/wav')})
            assert r3.status_code == 202, r3.text
            jid3 = r3.json()['id']
            for _ in range(60):
                s3 = client.get(f'/v1/generations/{jid3}').json()
                if s3['status'] in ('succeeded', 'failed'):
                    break
                time.sleep(.1)
            assert s3['status'] == 'succeeded', s3
            assert s3['parameters']['audio_type'] == 'add'
            assert s3['videos'] == ['ai2v_demo_1.mp4']

            # A job can be cancelled without leaving the GPU process running.
            r4 = client.post('/v1/generations',
                             data={'prompt': 'cancel me', 'mode': 'at2v'},
                             files={'audio_person1': ('audio.wav', io.BytesIO(sound), 'audio/wav')})
            assert r4.status_code == 202, r4.text
            jid4 = r4.json()['id']
            c = client.post(f'/v1/generations/{jid4}/cancel')
            assert c.status_code == 200, c.text
            for _ in range(60):
                s4 = client.get(f'/v1/generations/{jid4}').json()
                if s4['status'] in ('cancelled','failed'):
                    break
                time.sleep(.1)
            assert s4['status'] == 'cancelled', s4
