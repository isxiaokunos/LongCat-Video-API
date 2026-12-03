"""Single-GPU long-lived worker: holds LongCat Avatar model between requests.

Started as a subprocess of the FastAPI supervisor. Never run more than one
instance per GPU; flock prevents accidental double loading after a crash.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

from . import app as api
from .resident_engine import ResidentEngine


class Cancelled(Exception):
    pass


shutdown_requested = False
in_job = False
current_job_id: str | None = None


def cancellation_requested() -> bool:
    if current_job_id is None:
        return False
    try:
        command = json.loads((api.CFG.data_dir / f'resident_cancel_{os.getpid()}.json').read_text(encoding='utf-8'))
        return command.get('pid') == os.getpid() and command.get('job_id') == current_job_id
    except (OSError, ValueError, AttributeError):
        return False


def signal_handler(signum, frame):
    global shutdown_requested, in_job
    if signum == signal.SIGTERM:
        shutdown_requested = True
    if in_job and (shutdown_requested or cancellation_requested()):
        # Further signals must not interrupt exception handling/finalization.
        in_job = False
        raise Cancelled('worker shutdown' if signum == signal.SIGTERM else 'job cancelled')


class StreamMirror:
    """Feed tqdm's carriage returns into the proven per-step log collector."""
    encoding = 'utf-8'

    def __init__(self, collector, raw, formatted):
        self.collector = collector
        self.raw = raw
        self.formatted = formatted

    def write(self, value):
        if value:
            payload = value.encode('utf-8', 'replace')
            self.raw.write(payload)
            self.collector.receive(payload, self.formatted)
        return len(value)

    def flush(self):
        self.raw.flush()
        self.formatted.flush()

    def isatty(self):
        return False


@contextlib.contextmanager
def capture_job(job_id: str, segments: int):
    collector = api.InferenceLogCollector(job_id, segments)
    with collector.raw_path.open('ab', buffering=0) as raw, collector.text_path.open('ab', buffering=0) as readable:
        io = StreamMirror(collector, raw, readable)
        collector.emit('resident worker inference started (model already loaded)', readable)
        with contextlib.redirect_stdout(io), contextlib.redirect_stderr(io):
            try:
                yield collector
            finally:
                collector.finish(readable)


def set_state(state: str, *, error: str | None = None, job_id: str | None = None):
    path = api.CFG.data_dir / 'resident_state.json'
    state_obj = {'pid': os.getpid(), 'state': state, 'gpu': api.CFG.gpu,
                 'updated_at': api.now(), 'current_job': job_id,
                 'error': error}
    tmp = path.with_suffix('.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(state_obj, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def pop_job():
    with api.db() as con:
        con.execute('BEGIN IMMEDIATE')
        r = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
        if r:
            con.execute("UPDATE jobs SET status='running', started_at=?, progress=0.01, pid=? WHERE id=?",
                        (api.now(), os.getpid(), r['id']))
        return r


def run_job(engine: ResidentEngine, row) -> bool:
    """Return True after a poisoned CUDA context, prompting process restart."""
    global in_job, current_job_id
    jid = row['id']
    opts = json.loads(row['params_json'])
    error = None
    rc = 0
    poisoned = False
    current_job_id = jid
    try:
        set_state('running', job_id=jid)
        with capture_job(jid, int(opts['num_segments'])) as collector:
            try:
                in_job = True
                # Handles a command delivered before inference became interruptible.
                if shutdown_requested or cancellation_requested():
                    raise Cancelled('worker shutdown' if shutdown_requested else 'job cancelled')
                engine.infer(api.job_dir(jid), row['mode'], opts)
            except Cancelled as exc:
                rc, error = 130, str(exc)
                poisoned = True  # Interrupted CUDA work may leave unsafe transient state.
                print('[RESIDENT] Inference interrupted:', error, flush=True)
            except BaseException as exc:
                rc = 1
                error = f'{type(exc).__name__}: {exc}'[:400]
                poisoned = True
                traceback.print_exc()
            finally:
                in_job = False
                if shutdown_requested:
                    rc, error = 130, 'worker shutdown interrupted inference'
                elif rc == 0 and api.final_filename(row) is None:
                    rc, error = 1, 'expected MP4 missing after inference'
                with api.db() as con:
                    # The cancel endpoint takes the same write lock. Whichever
                    # transaction commits first determines the final outcome.
                    con.execute('BEGIN IMMEDIATE')
                    latest = con.execute('SELECT status, progress FROM jobs WHERE id=?', (jid,)).fetchone()
                    if latest and latest['status'] == 'cancelling':
                        rc, error = 130, 'cancelled by user'
                    status = 'cancelled' if latest and latest['status'] == 'cancelling' else ('succeeded' if rc == 0 else 'failed')
                    con.execute('UPDATE jobs SET status=?, error=?, return_code=?, finished_at=?, progress=?, pid=NULL '
                                'WHERE id=?',
                                (status, error, rc, api.now(), 1.0 if rc == 0 else
                                 latest['progress'], jid))
                print(f'[RESIDENT] FINAL job={jid} status={status} exit={rc} error={error}', flush=True)
    finally:
        in_job = False
        current_job_id = None
        set_state('stopping' if shutdown_requested else 'ready')
    return poisoned


def main():
    import fcntl

    global shutdown_requested
    api.CFG.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = api.CFG.data_dir / 'gpu_worker.lock'
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('[RESIDENT] GPU lock is already held: an older worker may still be alive.', flush=True)
            return 73
        # Exclusive GPU lock proves no other resident worker can be running.
        # Jobs from a crashed worker cannot safely resume in the middle of denoising.
        api.recover_jobs()
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGUSR1, signal_handler)
        profile = {
            'use_distill': os.getenv('LONGCAT_RESIDENT_USE_DISTILL', 'true').lower() in ('true','1','yes'),
            'use_int8': os.getenv('LONGCAT_RESIDENT_USE_INT8', 'false').lower() in ('true','1','yes'),
            'use_fp8': os.getenv('LONGCAT_RESIDENT_USE_FP8', 'false').lower() in ('true','1','yes'),
            'compile_dit': os.getenv('LONGCAT_RESIDENT_COMPILE_DIT', 'false').lower() in ('true','1','yes'),
            'compile_vae': os.getenv('LONGCAT_RESIDENT_COMPILE_VAE', 'false').lower() in ('true','1','yes'),
        }
        set_state('loading')
        engine = ResidentEngine(api.CFG.project, api.CFG.data_dir, profile)
        try:
            engine.load()
            set_state('ready')
            print('[RESIDENT] READY: LongCat weights retained on GPU; polling queue', flush=True)
            while not shutdown_requested:
                job = pop_job()
                if job:
                    if run_job(engine, job):
                        print('[RESIDENT] Fatal inference exception: restarting for fresh CUDA context', flush=True)
                        return 75
                else:
                    time.sleep(0.3)
        except Cancelled:
            print('[RESIDENT] Shutdown during initialization', flush=True)
        except BaseException as exc:
            traceback.print_exc()
            set_state('failed', error=f'{type(exc).__name__}: {exc}')
            return 1
        finally:
            try:
                engine.close()
            except Exception:
                traceback.print_exc()
            set_state('stopped')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
