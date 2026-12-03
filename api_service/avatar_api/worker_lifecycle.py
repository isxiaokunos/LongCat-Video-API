"""Linux queue ownership and verified recovery of an orphan resident worker."""
from __future__ import annotations

import contextlib
import os
import select
import signal
import time
from pathlib import Path


@contextlib.contextmanager
def queue_owner(data_dir: Path):
    import fcntl

    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / 'worker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another LongCat API owns this queue; use --workers 1') from exc
        yield


def _lock_owner(lock) -> int | None:
    """Read the kernel FLOCK owner, never trust a stale PID in a JSON file."""
    st = os.fstat(lock.fileno())
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] != 'FLOCK':
            continue
        major, minor, inode = fields[5].split(':')
        if (int(major, 16), int(minor, 16), int(inode)) == (
                os.major(st.st_dev), os.minor(st.st_dev), st.st_ino):
            return int(fields[4])
    return None


def _verify_worker(pid: int, data_dir: Path) -> None:
    proc = Path('/proc') / str(pid)
    command = (proc / 'cmdline').read_bytes().split(b'\0')
    environment = dict(item.split(b'=', 1) for item in
                       (proc / 'environ').read_bytes().split(b'\0') if b'=' in item)
    worker_module = any(command[i:i+2] == [b'-m', b'avatar_api.resident_worker']
                        for i in range(len(command) - 1))
    configured_dir = environment.get(b'LONGCAT_DATA_DIR')
    if (not worker_module or proc.stat().st_uid != os.getuid() or
            configured_dir is None or Path(os.fsdecode(configured_dir)).resolve() != data_dir.resolve()):
        raise RuntimeError('GPU lock owner is not a verified worker for this queue; refusing to signal it')


def _process_exited(pidfd: int) -> bool:
    poll = select.poll()
    poll.register(pidfd, select.POLLIN)
    return bool(poll.poll(0))


def recover_resident(data_dir: Path, grace: float = 45, kill_grace: float = 10) -> None:
    """Called only while holding queue_owner, before changing any task states.

    A pidfd pins the verified process identity across PID reuse. If Linux cannot
    establish identity, fail startup instead of killing an unrelated process.
    """
    import fcntl

    def available(lock):
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def wait_for_lock(lock, timeout, pidfd=None):
        deadline = time.monotonic() + timeout
        while True:
            # Releasing flock can precede interpreter/CUDA context teardown.
            # Require process exit as well before loading another model.
            if available(lock) and (pidfd is None or _process_exited(pidfd)):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)

    with (data_dir / 'gpu_worker.lock').open('a+') as lock:
        if available(lock):
            return
        if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
            raise RuntimeError('Orphan worker recovery requires Linux pidfd support')
        pid = _lock_owner(lock)
        if pid is None or pid <= 0:
            if wait_for_lock(lock, 1):
                return
            raise RuntimeError('Cannot identify GPU lock owner; refusing to start another worker')
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:
            if wait_for_lock(lock, kill_grace):
                return
            raise RuntimeError('GPU lock remained held after owner exited')
        try:
            try:
                _verify_worker(pid, data_dir)
            except FileNotFoundError:
                if wait_for_lock(lock, kill_grace):
                    return
                raise
            if _lock_owner(lock) != pid:
                if wait_for_lock(lock, kill_grace):
                    return
                raise RuntimeError('GPU lock ownership changed during recovery')
            print(f'[RESIDENT] Recovering verified orphan worker PID={pid}', flush=True)
            for sig, timeout in ((signal.SIGTERM, grace), (signal.SIGKILL, kill_grace)):
                try:
                    signal.pidfd_send_signal(pidfd, sig)
                except ProcessLookupError:
                    pass
                if wait_for_lock(lock, timeout, pidfd):
                    return
            raise RuntimeError('Orphan worker did not release GPU lock; startup stopped')
        finally:
            os.close(pidfd)
