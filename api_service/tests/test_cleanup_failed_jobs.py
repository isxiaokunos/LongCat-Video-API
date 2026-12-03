import importlib.util
import json
import os
from pathlib import Path
import sqlite3

import pytest


FAILED1 = '8780391c-96e0-4b07-bb94-687050cae961'
FAILED2 = '150b566f-657e-4a12-a0b7-d9d4532dcd4f'
RECOVERED = 'be52dcbd-3a11-4d17-b232-87a27c46a7da'


@pytest.fixture
def setup(tmp_path):
    spec = importlib.util.spec_from_file_location('cleanup_failed_jobs',
                Path(__file__).resolve().parents[1] / 'cleanup_failed_jobs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / 'project'
    app = project / 'api_service/avatar_api/app.py'
    app.parent.mkdir(parents=True)
    app.write_text('')
    data = project / 'api_data'
    data.mkdir()
    with sqlite3.connect(data / 'jobs.sqlite3') as con:
        con.execute('CREATE TABLE jobs(id TEXT PRIMARY KEY, status TEXT, error TEXT)')
        con.executemany('INSERT INTO jobs VALUES(?,?,?)', [
            (FAILED1, 'failed', 'invalid audio'), (FAILED2, 'failed', 'Broken pipe'),
            (RECOVERED, 'succeeded', None)])
    for jid in (FAILED1, FAILED2, RECOVERED):
        video = data / 'jobs' / jid / 'outputs' / 'video_continue_2.mp4'
        video.parent.mkdir(parents=True)
        video.write_bytes(('preserved partial video ' + jid).encode())
    return module, project, data


def rows(data):
    with sqlite3.connect(data / 'jobs.sqlite3') as con:
        return con.execute('SELECT * FROM jobs ORDER BY id').fetchall()


def test_archive_is_targeted_backed_up_and_preserves_partial_video(setup):
    module, project, data = setup
    before = rows(data)
    assert module.cleanup(project, data, [FAILED1, FAILED2]) is None
    assert rows(data) == before
    assert not (project / 'old').exists()
    archive = module.cleanup(project, data, [FAILED1, FAILED2], apply=True)
    assert rows(data) == [(RECOVERED, 'succeeded', None)]
    for jid in (FAILED1, FAILED2):
        assert not (data / 'jobs' / jid).exists()
        assert (archive / 'jobs' / jid / 'outputs/video_continue_2.mp4').read_bytes() == (
            'preserved partial video ' + jid).encode()
    assert (data / 'jobs' / RECOVERED).exists()
    with sqlite3.connect(archive / 'jobs_before_cleanup.sqlite3') as con:
        assert con.execute('SELECT * FROM jobs ORDER BY id').fetchall() == before
    assert json.loads((archive / 'manifest.json').read_text())['status'] == 'complete'
    assert module.cleanup(project, data, [FAILED1, FAILED2], apply=True) is None


def test_nonfailed_job_refuses_entire_batch(setup):
    module, project, data = setup
    before = rows(data)
    with pytest.raises(RuntimeError, match='expected failed'):
        module.cleanup(project, data, [FAILED1, RECOVERED], apply=True)
    assert rows(data) == before
    assert (data / 'jobs' / FAILED1).exists()
    assert not (project / 'old').exists()


def test_move_failure_rolls_back_database_and_prior_move(setup, monkeypatch):
    module, project, data = setup
    before = rows(data)
    original = Path.rename

    def fail_second(source, target):
        if source == data / 'jobs' / FAILED2:
            raise OSError('simulated filesystem failure')
        return original(source, target)

    monkeypatch.setattr(Path, 'rename', fail_second)
    with pytest.raises(OSError, match='simulated'):
        module.cleanup(project, data, [FAILED1, FAILED2], apply=True)
    assert rows(data) == before
    assert (data / 'jobs' / FAILED1 / 'outputs/video_continue_2.mp4').is_file()
    assert (data / 'jobs' / FAILED2 / 'outputs/video_continue_2.mp4').is_file()
    archive = next((project / 'old').iterdir())
    assert json.loads((archive / 'manifest.json').read_text())['status'] == 'rolled_back'


@pytest.mark.skipif(os.name != 'posix', reason='requires Linux flock')
def test_running_worker_blocks_cleanup(setup):
    import fcntl
    module, project, data = setup
    before = rows(data)
    with (data / 'gpu_worker.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='stop API and GPU worker'):
            module.cleanup(project, data, [FAILED1], apply=True)
    assert rows(data) == before
