"""Duration selection, legacy defaults and inference argument propagation."""
import ast
import asyncio
import json
from argparse import Namespace
from pathlib import Path

import httpx
import pytest

from longcat_video.avatar_duration import frames_for_seconds, total_frames, segments_for_seconds


@pytest.mark.parametrize('seconds,frames', [(None, 93), (4, 101), (6, 153),
                                          (6.12, 153), (6.13, 157), (15, 377), (10, 253)])
def test_supported_frame_rounding(seconds, frames):
    assert frames_for_seconds(seconds) == frames


@pytest.mark.parametrize('seconds', [0, -1, 3.72, 3.999, 15.001, 16, float('nan'), float('inf')])
def test_bad_duration_rejected(seconds):
    with pytest.raises(ValueError):
        frames_for_seconds(seconds)


@pytest.mark.parametrize('name', ['single', 'multi'])
def test_demo_setup_uses_request_duration(name):
    # Execute the real setup without importing CUDA/transformers or loading weights.
    path = Path(__file__).resolve().parents[2] / f'run_demo_avatar_{name}_audio_to_video.py'
    mod = ast.parse(path.read_text(encoding='utf-8'))
    generate = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == 'generate')
    begin = next(i for i, n in enumerate(generate.body)
                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'save_fps' for t in n.targets))
    end = next(i for i, n in enumerate(generate.body)
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'num_cond_frames' for t in n.targets))
    setup = compile(ast.Module(body=generate.body[begin:end+1], type_ignores=[]), str(path), 'exec')
    for seconds, expected in [(None, 93), (4, 101), (6, 153), (15, 377), (None, 93)]:
        env = {'args': Namespace(segment_seconds=seconds), 'model_type': 'avatar-v1.5',
               'frames_for_seconds': frames_for_seconds}
        exec(setup, env)
        assert (env['num_frames'], env['num_cond_frames'], env['save_fps']) == (expected, 13, 25)


@pytest.fixture
def api(monkeypatch, tmp_path):
    from avatar_api import app
    monkeypatch.setattr(app, 'CFG', app.Settings(project=tmp_path, data_dir=tmp_path, execution_mode='isolated'))
    monkeypatch.setattr(app, 'DB_PATH', tmp_path / 'jobs.sqlite3')
    monkeypatch.setattr(app, 'audio_duration', lambda _: 15.0)
    app.init_db()
    return app


def submit(api, fields):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url='http://test') as client:
            return await client.post('/v1/generations', data={'prompt': 'test', 'mode': 'at2v', **fields},
                                     files={'audio_person1': ('test.wav', b'audio', 'audio/wav')})
    return asyncio.run(run())


@pytest.mark.parametrize('fields,frames,segments', [({}, 93, 1),
    ({'segment_seconds': '4'}, 101, 1),
    ({'segment_seconds': '15'}, 377, 1),
    ({'num_segments': '3', 'segment_seconds': '6'}, 153, 3),
    ({'auto_segments': 'true'}, 93, 5),
    ({'auto_segments': 'true', 'segment_seconds': '6'}, 153, 3)])
@pytest.mark.parametrize('execution_mode', ['isolated', 'resident'])
def test_job_timing_and_both_execution_paths(api, monkeypatch, fields, frames, segments, execution_mode):
    monkeypatch.setattr(api, 'CFG', api.Settings(project=api.CFG.project,
                                               data_dir=api.CFG.data_dir, execution_mode=execution_mode))
    for name, value in {'USE_DISTILL': True, 'USE_INT8': False, 'USE_FP8': False,
                        'COMPILE_DIT': False, 'COMPILE_VAE': False}.items():
        monkeypatch.setenv('LONGCAT_RESIDENT_' + name, str(value).lower())
    response = submit(api, fields)
    assert response.status_code == 202, response.text
    job = response.json()
    opts = job['parameters']
    assert opts['num_frames'] == frames
    assert opts['effective_segment_seconds'] == frames / 25
    assert opts['continuation_seconds'] == (frames - 13) / 25
    assert job['segments_total'] == segments
    assert job['estimated_video_seconds'] == total_frames(segments, frames) / 25
    command = api.build_command(job['id'], 'at2v', opts)
    assert any(a.startswith('--segment_seconds=') for a in command) == ('segment_seconds' in fields)
    from avatar_api.resident_engine import args_from_options
    args = args_from_options(api.CFG.project, api.job_dir(job['id']), 'at2v', opts)
    assert frames_for_seconds(args.segment_seconds) == frames


@pytest.mark.parametrize('seconds', ['0', '-1', '3.72', '3.999', '15.001', '16', 'nan', 'inf', 'invalid'])
def test_api_rejects_bad_duration_without_creating_job(api, seconds):
    assert submit(api, {'segment_seconds': seconds}).status_code == 422
    with api.db() as con:
        assert con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] == 0


def test_auto_segments_covers_audio_after_overlap():
    assert segments_for_seconds(6.12, 153) == 1
    assert segments_for_seconds(6.13, 153) == 2
    assert segments_for_seconds(11.72, 153) == 2
    assert segments_for_seconds(11.73, 153) == 3


def test_custom_duration_auto_segments_obeys_configured_limit(api, monkeypatch):
    monkeypatch.setattr(api, 'CFG', api.Settings(project=api.CFG.project,
        data_dir=api.CFG.data_dir, execution_mode='isolated', max_segments=2))
    response = submit(api, {'segment_seconds': '6', 'auto_segments': 'true'})
    assert response.status_code == 422
    with api.db() as con:
        assert con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] == 0
    assert not list((api.CFG.data_dir / 'jobs').iterdir())


def test_previous_job_response_keeps_legacy_timing(api):
    job = submit(api, {}).json()
    with api.db() as con:
        con.execute('UPDATE jobs SET params_json=? WHERE id=?', (json.dumps({}), job['id']))
    assert api.response_job(api.get_row(job['id']))['estimated_video_seconds'] == 3.72
