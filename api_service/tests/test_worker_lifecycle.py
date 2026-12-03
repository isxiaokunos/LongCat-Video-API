"""Orphan recovery tests; real flock/pidfd cases require Linux, no GPU."""
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from avatar_api import worker_lifecycle as lifecycle


def test_kernel_lock_owner_uses_device_and_inode(monkeypatch, tmp_path):
    lock_path = tmp_path / 'gpu_worker.lock'
    lock_path.touch()
    inode = lock_path.stat().st_ino
    proc_locks = tmp_path / 'proc_locks'
    proc_locks.write_text(
        f'1: POSIX ADVISORY WRITE 99 08:01:{inode} 0 EOF\n'
        f'2: FLOCK ADVISORY WRITE 88 08:02:{inode} 0 EOF\n'
        f'3: FLOCK ADVISORY WRITE 77 08:01:{inode} 0 EOF\n'
        f'3: -> FLOCK ADVISORY WRITE 66 08:01:{inode} 0 EOF\n')
    monkeypatch.setattr(lifecycle, 'Path', lambda _: proc_locks)
    monkeypatch.setattr(os, 'major', lambda _: 8, raising=False)
    monkeypatch.setattr(os, 'minor', lambda _: 1, raising=False)
    with lock_path.open() as lock:
        assert lifecycle._lock_owner(lock) == 77


@pytest.mark.parametrize('wrong', ['command', 'directory', 'user', None])
def test_worker_identity_validation(monkeypatch, tmp_path, wrong):
    proc_root = tmp_path / 'proc'
    proc = proc_root / '123'
    proc.mkdir(parents=True)
    (proc / 'cmdline').write_bytes(b'python\0-m\0' + (
        b'other.worker' if wrong == 'command' else b'avatar_api.resident_worker') + b'\0')
    configured = tmp_path / 'other' if wrong == 'directory' else tmp_path
    (proc / 'environ').write_bytes(b'LONGCAT_DATA_DIR=' + os.fsencode(configured) + b'\0')
    monkeypatch.setattr(lifecycle, 'Path', lambda value: proc_root if value == '/proc' else Path(value))
    monkeypatch.setattr(os, 'getuid', lambda: proc.stat().st_uid + (1 if wrong == 'user' else 0), raising=False)
    if wrong:
        with pytest.raises(RuntimeError, match='not a verified worker'):
            lifecycle._verify_worker(123, tmp_path)
    else:
        lifecycle._verify_worker(123, tmp_path)


@pytest.mark.parametrize('verified', [True, False])
def test_recovery_signals_only_verified_identity(monkeypatch, tmp_path, verified):
    released = False
    sent = []

    def flock(*_):
        if not released:
            raise BlockingIOError()

    monkeypatch.setitem(sys.modules, 'fcntl', types.SimpleNamespace(flock=flock, LOCK_EX=2, LOCK_NB=4))
    monkeypatch.setattr(lifecycle, '_lock_owner', lambda _: 1234)
    monkeypatch.setattr(lifecycle, '_process_exited', lambda _: released)
    def verify(pid, path):
        assert pid == 1234 and path == tmp_path
        if not verified:
            raise RuntimeError('not a verified worker')
    monkeypatch.setattr(lifecycle, '_verify_worker', verify)
    monkeypatch.setattr(os, 'pidfd_open', lambda pid: os.open(tmp_path / 'gpu_worker.lock', os.O_RDONLY), raising=False)
    monkeypatch.setattr(signal, 'SIGKILL', 9, raising=False)
    def send(pidfd, sig):
        nonlocal released
        os.fstat(pidfd)  # Identity handle remains open through signaling.
        sent.append(sig)
        released = True
    monkeypatch.setattr(signal, 'pidfd_send_signal', send, raising=False)
    if verified:
        lifecycle.recover_resident(tmp_path)
        assert sent == [signal.SIGTERM]
    else:
        with pytest.raises(RuntimeError, match='not a verified worker'):
            lifecycle.recover_resident(tmp_path)
        assert sent == []


linux = pytest.mark.skipif(sys.platform != 'linux', reason='Requires Linux flock and pidfd')


@linux
def test_queue_lock_excludes_duplicate_api(tmp_path):
    with lifecycle.queue_owner(tmp_path):
        with pytest.raises(RuntimeError, match='Another LongCat API'):
            with lifecycle.queue_owner(tmp_path):
                pytest.fail('A second API acquired the queue')
    with lifecycle.queue_owner(tmp_path):
        pass


@linux
@pytest.mark.parametrize('ignore_term', [False, True])
def test_recover_real_orphan_worker(tmp_path, ignore_term):
    package = tmp_path / 'avatar_api'
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'resident_worker.py').write_text('''
import fcntl, os, signal, time
from pathlib import Path
data = Path(os.environ['LONGCAT_DATA_DIR'])
with (data / 'gpu_worker.lock').open('a+') as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if os.environ.get('IGNORE_TERM') == '1':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (data / 'ready').touch()
    while True:
        time.sleep(.05)
''')
    env = dict(os.environ, PYTHONPATH=str(tmp_path), LONGCAT_DATA_DIR=str(tmp_path),
               IGNORE_TERM='1' if ignore_term else '0')
    child = subprocess.Popen([sys.executable, '-m', 'avatar_api.resident_worker'],
                             cwd=tmp_path, env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / 'ready').exists():
            assert child.poll() is None
            assert time.monotonic() < deadline
            time.sleep(.02)
        with lifecycle.queue_owner(tmp_path):
            lifecycle.recover_resident(tmp_path, grace=.2, kill_grace=2)
        assert child.wait(timeout=2) == -(signal.SIGKILL if ignore_term else signal.SIGTERM)
        # Lock is now free and another startup does not signal any process.
        lifecycle.recover_resident(tmp_path)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=2)
