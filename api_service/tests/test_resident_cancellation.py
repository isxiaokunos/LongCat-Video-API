"""Cancellation races and watchdog recovery, without loading GPU models."""
import json
import os
import signal
import subprocess
import sys
import uuid

import pytest

from avatar_api import app as api
from avatar_api import resident_worker as worker


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(api, 'CFG', api.Settings(
        project=tmp_path, data_dir=tmp_path, execution_mode='resident',
        cancel_timeout_seconds=5))
    monkeypatch.setattr(api, 'DB_PATH', tmp_path / 'jobs.sqlite3')
    monkeypatch.setattr(worker, 'current_job_id', None)
    monkeypatch.setattr(worker, 'in_job', False)
    monkeypatch.setattr(worker, 'shutdown_requested', False)
    monkeypatch.setattr(signal, 'SIGUSR1', getattr(signal, 'SIGUSR1', 10), raising=False)
    api.init_db()


def job(status='queued', pid=None):
    jid = str(uuid.uuid4())
    (api.job_dir(jid) / 'outputs').mkdir(parents=True)
    with api.db() as con:
        con.execute('INSERT INTO jobs(id,mode,status,created_at,num_segments,params_json,pid) '
                    'VALUES(?,?,?,?,?,?,?)',
                    (jid, 'ai2v', status, api.now(), 1, json.dumps({'num_segments': 1}), pid))
    return jid


def command(jid):
    path = api.CFG.data_dir / f'resident_cancel_{os.getpid()}.json'
    path.write_text(json.dumps({'pid': os.getpid(), 'job_id': jid}), encoding='utf-8')


def test_late_signal_for_previous_job_does_not_interrupt_next(configured):
    previous = job('cancelled')
    current = job()
    command(previous)

    class Engine:
        def infer(self, jd, mode, options):
            worker.signal_handler(signal.SIGUSR1, None)
            (jd / 'outputs' / 'ai2v_demo_1.mp4').write_bytes(b'fake mp4')

    assert worker.run_job(Engine(), worker.pop_job()) is False
    assert api.get_row(current)['status'] == 'succeeded'
    assert api.get_row(previous)['status'] == 'cancelled'


def test_cancel_before_inference_is_not_lost(configured):
    jid = job()
    row = worker.pop_job()
    api.cancel(jid)
    command(jid)
    # The signal arrives before run_job makes inference interruptible.
    worker.signal_handler(signal.SIGUSR1, None)

    class Engine:
        def infer(self, *args):
            pytest.fail('An already cancelled job must not start inference')

    assert worker.run_job(Engine(), row) is True
    assert api.get_row(jid)['status'] == 'cancelled'


def test_signal_interrupts_matching_job_only_once(configured, monkeypatch):
    jid = job()
    row = worker.pop_job()

    class Engine:
        def infer(self, *args):
            api.cancel(jid)
            command(jid)
            worker.signal_handler(signal.SIGUSR1, None)
            pytest.fail('The matching job should have been interrupted')

    # Repeated wakeups during cancellation cleanup must be harmless.
    original_state = worker.set_state

    def set_state(state, **kwargs):
        if state == 'ready':
            worker.signal_handler(signal.SIGUSR1, None)
        original_state(state, **kwargs)

    monkeypatch.setattr(worker, 'set_state', set_state)
    assert worker.run_job(Engine(), row) is True
    assert api.get_row(jid)['status'] == 'cancelled'
    assert worker.current_job_id is None


def test_cancel_accepted_during_completion_wins(configured, monkeypatch):
    jid = job()
    row = worker.pop_job()

    class Engine:
        def infer(self, jd, *args):
            (jd / 'outputs' / 'ai2v_demo_1.mp4').write_bytes(b'fake mp4')

    original = api.final_filename
    cancelling = False

    def final_filename(row):
        nonlocal cancelling
        # This hook ran after the stale status read in the original worker.
        if not cancelling:
            cancelling = True
            api.cancel(jid)
            command(jid)
            worker.signal_handler(signal.SIGUSR1, None)
        return original(row)

    monkeypatch.setattr(api, 'final_filename', final_filename)
    worker.run_job(Engine(), row)
    result = api.get_row(jid)
    assert result['status'] == 'cancelled'
    assert result['return_code'] == 130
    assert result['progress'] < 1


class Child:
    pid = 12345
    returncode = None
    killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True


def test_watchdog_waits_for_exit_then_recovers_and_restarts(configured, monkeypatch):
    manager = api.ResidentManager()
    child = Child()
    manager.child = child
    cancelled = job('cancelling', child.pid)
    queued = job()
    unrelated = job('running', child.pid + 1)
    clock = [100.0]
    monkeypatch.setattr(api.time, 'monotonic', lambda: clock[0])
    signals = []
    monkeypatch.setattr(api.os, 'kill', lambda pid, sig: signals.append((pid, sig)))
    manager.check_cancellations()
    payload = json.loads((api.CFG.data_dir / f'resident_cancel_{child.pid}.json').read_text())
    assert payload == {'pid': child.pid, 'job_id': cancelled}
    assert signals == [(child.pid, signal.SIGUSR1)]
    clock[0] += 4
    manager.check_cancellations()
    assert not child.killed
    clock[0] += 1
    manager.check_cancellations()
    assert child.killed
    manager.finish_exited_worker()
    assert api.get_row(cancelled)['status'] == 'cancelling'
    child.returncode = -9

    def spawn(*args, **kwargs):
        assert api.get_row(cancelled)['status'] == 'cancelled'
        assert api.get_row(queued)['status'] == 'queued'
        assert api.get_row(unrelated)['status'] == 'running'
        manager.stop.set()
        next_child = Child()
        next_child.pid += 2
        return next_child

    monkeypatch.setattr(api.subprocess, 'Popen', spawn)
    monkeypatch.setattr(manager.stop, 'wait', lambda _: False)
    monkeypatch.setattr(manager.wake, 'wait', lambda _: None)
    manager.monitor()
    assert manager.child is not child
    result = api.get_row(cancelled)
    assert result['pid'] is None
    assert result['return_code'] == -9
    assert 'timed out' in result['error']


def test_expired_cancel_does_not_kill_worker_after_job_switch(configured, monkeypatch):
    manager = api.ResidentManager()
    manager.child = Child()
    jid = job('cancelling', manager.child.pid)
    monkeypatch.setattr(api.os, 'kill', lambda *args: None)
    manager.check_cancellations()
    manager._cancel_since[jid] -= 100
    with api.db() as con:
        con.execute("UPDATE jobs SET status='cancelled', pid=NULL WHERE id=?", (jid,))
    following = job('running', manager.child.pid)
    manager.check_cancellations()
    assert not manager.child.killed
    assert api.get_row(following)['status'] == 'running'


@pytest.mark.skipif(sys.platform != 'linux', reason='requires Linux signals')
def test_unresponsive_real_child_is_reaped(configured):
    child = subprocess.Popen([sys.executable, '-u', '-c',
        'import signal,time; signal.signal(signal.SIGUSR1, signal.SIG_IGN); '
        'print("ready", flush=True); time.sleep(60)'], stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b'ready'
        manager = api.ResidentManager()
        manager.child = child
        jid = job('cancelling', child.pid)
        queued = job()
        manager.check_cancellations()
        manager._cancel_since[jid] -= 100
        manager.check_cancellations()
        child.wait(timeout=5)
        manager.finish_exited_worker()
        assert api.get_row(jid)['status'] == 'cancelled'
        assert api.get_row(queued)['status'] == 'queued'
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        child.stdout.close()
