"""CPU regressions for media validation, event-loop responsiveness and startup."""
import asyncio
import contextlib
import io
import json
import threading
import uuid

import httpx
import pytest
from PIL import Image


@pytest.fixture
def api(monkeypatch, tmp_path):
    from avatar_api import app
    monkeypatch.setattr(app, 'CFG', app.Settings(project=tmp_path, data_dir=tmp_path,
                                               execution_mode='isolated'))
    monkeypatch.setattr(app, 'DB_PATH', tmp_path / 'jobs.sqlite3')
    app.init_db()
    return app


def insert_job(api, status='running'):
    jid = str(uuid.uuid4())
    with api.db() as con:
        con.execute('INSERT INTO jobs(id,mode,status,created_at,num_segments,params_json) VALUES(?,?,?,?,?,?)',
                    (jid, 'multi_ai2v', status, api.now(), 1, '{}'))
    return jid


def test_schema_init_preserves_active_jobs_until_explicit_recovery(api):
    running = insert_job(api)
    cancelling = insert_job(api, 'cancelling')
    queued = insert_job(api, 'queued')
    api.init_db()
    assert api.get_row(running)['status'] == 'running'
    api.recover_jobs()
    assert api.get_row(running)['status'] == 'failed'
    assert api.get_row(cancelling)['status'] == 'cancelled'
    assert api.get_row(queued)['status'] == 'queued'


def test_duplicate_start_does_not_recover_jobs(api, monkeypatch):
    jid = insert_job(api)

    @contextlib.contextmanager
    def occupied(_):
        raise RuntimeError('queue is owned')
        yield

    monkeypatch.setattr(api, 'queue_owner', occupied)
    async def start():
        with pytest.raises(RuntimeError, match='queue is owned'):
            async with api.lifespan(api.app):
                pytest.fail('Duplicate API must not start')
    asyncio.run(start())
    assert api.get_row(jid)['status'] == 'running'


def test_start_recovers_worker_before_changing_rows(api, monkeypatch):
    jid = insert_job(api)
    calls = []

    @contextlib.contextmanager
    def owner(_):
        calls.append('locked')
        yield
        calls.append('unlocked')

    def recover(_):
        assert calls == ['locked']
        assert api.get_row(jid)['status'] == 'running'
        calls.append('recovered')

    class Worker:
        def start(self):
            assert api.get_row(jid)['status'] == 'failed'
            calls.append('started')
        def shutdown(self):
            calls.append('stopped')

    monkeypatch.setattr(api, 'queue_owner', owner)
    monkeypatch.setattr(api, 'recover_resident', recover)
    monkeypatch.setattr(api, 'WORKER', Worker())
    async def start():
        async with api.lifespan(api.app):
            assert calls[-1] == 'started'
    asyncio.run(start())
    assert calls == ['locked', 'recovered', 'started', 'stopped', 'unlocked']


def image_bytes():
    output = io.BytesIO()
    Image.new('RGB', (64, 64)).save(output, format='PNG')
    return output.getvalue()


@pytest.mark.parametrize('bbox', [
    {'person1': [64, 0, 65, 32], 'person2': [0, 32, 64, 64]},
    {'person1': [0, 0, 64, 32], 'person2': [0, 32, 64, 65]},
    {'person1': [0, 0, 64, 32], 'person2': [0, 32, 64, 64], 'others': [0, 64, 10, 70]},
    {'others': [0, 0, 32, 32]},
])
def test_invalid_bbox_rejected_before_enqueue(api, bbox):
    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            return await client.post('/v1/generations', data={
                'prompt': 'two speakers', 'mode': 'multi_ai2v', 'bbox': json.dumps(bbox)}, files={
                'image': ('test.png', image_bytes(), 'image/png'),
                'audio_person1': ('test.wav', b'audio', 'audio/wav')})
    response = asyncio.run(submit())
    assert response.status_code == 422
    assert 'bbox.' in response.json()['detail']
    with api.db() as con:
        assert con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] == 0
    assert not list((api.CFG.data_dir / 'jobs').iterdir())


def test_bbox_at_image_edge_is_valid(api):
    bbox = api.validate_bbox('{"person1":[0,0,64,32],"person2":[0,32,64,64]}')
    api.check_bbox_bounds(bbox, (64, 64))


@pytest.mark.parametrize('blocked', ['check_image', 'audio_duration'])
def test_media_probe_does_not_block_health_requests(api, monkeypatch, blocked):
    entered, release = threading.Event(), threading.Event()
    original = getattr(api, blocked)

    def probe(path):
        entered.set()
        assert release.wait(3), 'media validation blocked the event loop'
        return original(path) if blocked == 'check_image' else 1.0

    monkeypatch.setattr(api, blocked, probe)
    monkeypatch.setattr(api, 'audio_duration', probe if blocked == 'audio_duration' else lambda _: 1.0)
    async def submit_and_poll():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            task = asyncio.create_task(client.post('/v1/generations', data={'prompt': 'test'}, files={
                'image': ('test.png', image_bytes(), 'image/png'),
                'audio_person1': ('test.wav', b'audio', 'audio/wav')}))
            try:
                for _ in range(200):
                    if entered.is_set():
                        break
                    await asyncio.sleep(.005)
                assert entered.is_set()
                response = await asyncio.wait_for(client.get('/healthz'), timeout=1)
                assert response.status_code == 200
            finally:
                release.set()
                result = await task
            assert result.status_code == 202, result.text
    asyncio.run(submit_and_poll())


@pytest.mark.parametrize('mode,server_int8,server_fp8,fields,status,expected', [
    ('resident', False, True, {}, 202, (False, True)),
    ('resident', False, True, {'use_fp8': 'true'}, 202, (False, True)),
    ('resident', False, True, {'use_fp8': 'false'}, 422, None),
    ('resident', False, False, {}, 202, (False, False)),
    ('resident', False, False, {'use_fp8': 'true'}, 422, None),
    ('resident', True, False, {}, 202, (True, False)),
    ('isolated', False, True, {}, 202, (False, False)),
    ('isolated', False, False, {'use_fp8': 'true'}, 202, (False, True)),
    ('isolated', False, False, {'use_fp8': 'true', 'use_int8': 'true'}, 422, None),
])
def test_optional_precision_inherits_only_in_resident_mode(
        api, monkeypatch, mode, server_int8, server_fp8, fields, status, expected):
    monkeypatch.setattr(api, 'CFG', api.Settings(
        project=api.CFG.project, data_dir=api.CFG.data_dir, execution_mode=mode))
    for name, value in {'USE_DISTILL': True, 'USE_INT8': server_int8,
                        'USE_FP8': server_fp8, 'COMPILE_DIT': False,
                        'COMPILE_VAE': False}.items():
        monkeypatch.setenv('LONGCAT_RESIDENT_' + name, str(value).lower())
    (api.CFG.project / 'weights/LongCat-Video-Avatar-1.6/base_model_int8').mkdir(parents=True)
    monkeypatch.setattr(api, 'audio_duration', lambda _: 1.0)

    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            return await client.post('/v1/generations', data={
                'prompt': 'test', 'mode': 'at2v', **fields}, files={
                'audio_person1': ('test.wav', b'audio', 'audio/wav')})

    response = asyncio.run(submit())
    assert response.status_code == status, response.text
    with api.db() as con:
        rows = con.execute('SELECT params_json FROM jobs').fetchall()
    if expected is None:
        assert not rows
    else:
        options = json.loads(rows[0]['params_json'])
        assert (options['use_int8'], options['use_fp8']) == expected
        assert type(options['use_int8']) is type(options['use_fp8']) is bool


@pytest.mark.parametrize('mode,dit,vae,fields,status,expected', [
    ('resident', True, False, {}, 202, (True, False)),
    ('resident', False, True, {}, 202, (False, True)),
    ('resident', True, True, {}, 202, (True, True)),
    ('resident', True, False, {'compile_dit': 'false'}, 422, None),
    ('resident', False, True, {'compile_vae': 'false'}, 422, None),
    ('resident', False, False, {'compile_dit': 'true'}, 422, None),
    ('resident', True, False, {'compile_dit': 'true'}, 202, (True, False)),
    ('isolated', True, True, {}, 202, (False, False)),
    ('isolated', False, False, {'compile_dit': 'true'}, 202, (True, False)),
])
def test_optional_compilation_inherits_loaded_fp8_profile(
        api, monkeypatch, mode, dit, vae, fields, status, expected):
    monkeypatch.setattr(api, 'CFG', api.Settings(
        project=api.CFG.project, data_dir=api.CFG.data_dir, execution_mode=mode))
    for name, value in {'USE_DISTILL': True, 'USE_INT8': False, 'USE_FP8': True,
                        'COMPILE_DIT': dit, 'COMPILE_VAE': vae}.items():
        monkeypatch.setenv('LONGCAT_RESIDENT_' + name, str(value).lower())
    monkeypatch.setattr(api, 'audio_duration', lambda _: 1.0)

    async def submit():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            return await client.post('/v1/generations', data={
                'prompt': 'test', 'mode': 'at2v', **fields}, files={
                'audio_person1': ('test.wav', b'audio', 'audio/wav')})

    response = asyncio.run(submit())
    assert response.status_code == status, response.text
    with api.db() as con:
        rows = con.execute('SELECT params_json FROM jobs').fetchall()
    if expected is None:
        assert not rows
    else:
        options = json.loads(rows[0]['params_json'])
        assert (options['compile_dit'], options['compile_vae']) == expected
        assert type(options['compile_dit']) is type(options['compile_vae']) is bool
        assert options['use_fp8'] is (mode == 'resident')
