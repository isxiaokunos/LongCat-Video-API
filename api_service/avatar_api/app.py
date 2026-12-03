"""LongCat Avatar HTTP API, with a persistent single-GPU inference worker by default.

Use LONGCAT_EXECUTION_MODE=isolated to retain the original per-job torchrun mode.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import signal
import site
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from .worker_lifecycle import queue_owner, recover_resident
from longcat_video.avatar_duration import (
    frames_for_seconds, total_frames, segments_for_seconds,
    MIN_SEGMENT_SECONDS, MAX_SEGMENT_SECONDS,
)


@dataclass(frozen=True)
class Settings:
    project: Path = Path(os.getenv("LONGCAT_PROJECT_DIR", str(Path(__file__).resolve().parents[2]))).resolve()
    gpu: str = os.getenv("LONGCAT_GPU", "0")
    data_dir: Path = Path(os.getenv("LONGCAT_DATA_DIR", str(Path(os.getenv("LONGCAT_PROJECT_DIR", str(Path(__file__).resolve().parents[2]))) / "api_data"))).resolve()
    execution_mode: str = os.getenv("LONGCAT_EXECUTION_MODE", "resident")
    max_queue: int = int(os.getenv("LONGCAT_MAX_QUEUE", "20"))
    max_segments: int = int(os.getenv("LONGCAT_MAX_SEGMENTS", "240"))
    max_audio_mb: int = int(os.getenv("LONGCAT_MAX_AUDIO_MB", "200"))
    max_image_mb: int = int(os.getenv("LONGCAT_MAX_IMAGE_MB", "20"))
    cancel_timeout_seconds: float = float(os.getenv("LONGCAT_CANCEL_TIMEOUT_SECONDS", "30"))


CFG = Settings()
DB_PATH = CFG.data_dir / "jobs.sqlite3"
ACTIVE_STATUSES = ("queued", "running", "cancelling")
VIDEO_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
JOB_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
RE_SEG = re.compile(r"Generating segment\s+(\d+)\s*/\s*(\d+)")
RE_DENOISE = re.compile(r"Denoising:\s*(\d{1,3})%.*?\|\s*(\d+)\s*/\s*(\d+)")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    return con


def init_db() -> None:
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            progress REAL NOT NULL DEFAULT 0,
            current_segment INTEGER NOT NULL DEFAULT 0,
            num_segments INTEGER NOT NULL,
            params_json TEXT NOT NULL,
            error TEXT,
            pid INTEGER,
            return_code INTEGER,
            denoising_step INTEGER NOT NULL DEFAULT 0,
            denoising_steps_total INTEGER NOT NULL DEFAULT 0,
            denoising_percent REAL NOT NULL DEFAULT 0,
            last_progress_at TEXT
        )""")
        # Keep previously deployed SQLite databases compatible with this release.
        cols = {row[1] for row in con.execute("PRAGMA table_info(jobs)")}
        migrations = {
            "denoising_step": "INTEGER NOT NULL DEFAULT 0",
            "denoising_steps_total": "INTEGER NOT NULL DEFAULT 0",
            "denoising_percent": "REAL NOT NULL DEFAULT 0",
            "last_progress_at": "TEXT",
        }
        for col, definition in migrations.items():
            if col not in cols:
                con.execute(f"ALTER TABLE jobs ADD COLUMN {col} {definition}")


def recover_jobs() -> None:
    # Only call after obtaining the queue lock and stopping any orphan worker.
    with db() as con:
        con.execute("""UPDATE jobs SET
            status=CASE WHEN status='cancelling' THEN 'cancelled' ELSE 'failed' END,
            finished_at=?, pid=NULL,
            error='Previous worker stopped before completing task; inspect run.log'
            WHERE status IN ('running','cancelling')""", (now(),))


def get_row(job_id: str) -> sqlite3.Row:
    if not JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(404, "job not found")
    with db() as con:
        r = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "job not found")
    return r


def job_dir(job_id: str) -> Path:
    # Only UUIDs are allowed, so this cannot escape the data directory.
    if not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid job ID")
    return CFG.data_dir / "jobs" / job_id


def output_files(job_id: str) -> list[str]:
    base = job_dir(job_id) / "outputs"
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".mp4")


def final_filename(r: sqlite3.Row) -> str | None:
    files = output_files(r["id"])
    if not files:
        return None
    if r["num_segments"] > 1:
        expected = f"video_continue_{r['num_segments']}.mp4"
    else:
        expected = "at2v_demo_1.mp4" if r["mode"] == "at2v" else "ai2v_demo_1.mp4"
    return expected if expected in files else None


def response_job(r: sqlite3.Row) -> dict:
    job_id = r["id"]
    parameters = json.loads(r["params_json"])
    final = final_filename(r)
    with db() as con:
        queue_position = con.execute(
            "SELECT COUNT(*) FROM jobs WHERE status='queued' AND rowid <= (SELECT rowid FROM jobs WHERE id=?)",
            (r["id"],),
        ).fetchone()[0] if r["status"] == "queued" else None
    return {
        "id": job_id, "model": "LongCat-Video-Avatar-1.6", "mode": r["mode"],
        "status": r["status"], "created_at": r["created_at"],
        "started_at": r["started_at"], "finished_at": r["finished_at"],
        "progress": round(r["progress"], 4), "current_segment": r["current_segment"],
        "segments_total": r["num_segments"], "queue_position": queue_position,
        "denoising_step": r["denoising_step"],
        "denoising_steps_total": r["denoising_steps_total"],
        "denoising_percent": round(r["denoising_percent"], 1),
        "last_progress_at": r["last_progress_at"],
        "estimated_video_seconds": round(total_frames(r["num_segments"],
            parameters.get("num_frames", 93)) / 25, 2),
        "parameters": parameters,
        "error": r["error"], "return_code": r["return_code"],
        "videos": output_files(job_id),
        "video_url": f"/v1/generations/{job_id}/video" if r["status"] == "succeeded" and final else None,
        "status_url": f"/v1/generations/{job_id}",
        "logs_url": f"/v1/generations/{job_id}/logs",
    }



def validate_bbox(bbox: str | None) -> dict | None:
    if bbox is None or not bbox.strip():
        return None
    try:
        data = json.loads(bbox)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, f"bbox must be JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or any(k not in {"person1", "person2", "others"} for k in data):
        raise HTTPException(422, "bbox accepts person1/person2/others keys")
    def valid_rect(v: object) -> bool:
        return isinstance(v, list) and len(v) == 4 and all(type(n) is int and n >= 0 for n in v) and v[0] < v[2] and v[1] < v[3]
    if ("person1" in data) != ("person2" in data):
        raise HTTPException(422, "bbox needs both person1 and person2 or neither")
    for key in ("person1", "person2"):
        if key in data and not valid_rect(data[key]):
            raise HTTPException(422, f"bbox.{key} must be [ymin,xmin,ymax,xmax]")
    if "others" in data:
        o = data["others"]
        if not isinstance(o, list) or len(o) % 4 or any(not valid_rect(o[i:i+4]) for i in range(0, len(o), 4)):
            raise HTTPException(422, "bbox.others must be a flat list of 4-number rectangles")
    return data


def check_bbox_bounds(bbox: dict | None, size: tuple[int, int]) -> None:
    if not bbox:
        return
    width, height = size
    rectangles = [(key, bbox[key]) for key in ('person1', 'person2') if key in bbox]
    others = bbox.get('others', [])
    rectangles.extend(('others', others[i:i+4]) for i in range(0, len(others), 4))
    # Upstream's implicit split masks use half the image width when no speaker
    # boxes are provided. Require explicit boxes for additional people.
    if others and 'person1' not in bbox:
        raise HTTPException(422, 'bbox.others requires explicit person1/person2 boxes')
    for key, (ymin, xmin, ymax, xmax) in rectangles:
        if not (0 <= ymin < ymax <= height and 0 <= xmin < xmax <= width):
            raise HTTPException(422, f'bbox.{key} must fit inside image dimensions {width}x{height}')


async def save_upload(upload: UploadFile, path: Path, allowed: set[str], max_bytes: int) -> None:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(422, f"Unsupported file extension: {suffix}; supported: {sorted(allowed)}")
    consumed = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > max_bytes:
                    raise HTTPException(413, "Uploaded file exceeds size limit")
                out.write(chunk)
    finally:
        await upload.close()
    if consumed == 0:
        raise HTTPException(422, "Empty uploaded file")


def audio_duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=20, check=True,
        )
        meta = json.loads(out.stdout)
        if not meta.get("streams"):
            raise ValueError("No audio stream")
        dur = float(meta.get("format", {}).get("duration", 0))
        if not math.isfinite(dur) or dur <= 0:
            raise ValueError("Invalid audio duration")
        return dur
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
        raise HTTPException(422, f"ffprobe could not decode audio: {path.name}: {exc}") from exc


def check_image(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            if im.width * im.height > 40_000_000:
                raise ValueError("image exceeds 40 megapixels")
            size = im.size
            im.verify()
            return size
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise HTTPException(422, f"Invalid image: {exc}") from exc


def cuda_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = CFG.gpu
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # The venv's PyTorch/cuDNN libraries are not always on the dynamic loader path for ONNX Runtime.
    libs: list[str] = []
    for sp in site.getsitepackages():
        root = Path(sp) / "nvidia"
        for item in ("cudnn", "cublas", "cufft", "cuda_runtime", "cuda_nvrtc", "curand", "cusolver", "cusparse", "nvjitlink"):
            p = root / item / "lib"
            if p.is_dir():
                libs.append(str(p))
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(libs)
    return env


def build_command(job_id: str, mode: str, options: dict) -> list[str]:
    script = "run_demo_avatar_multi_audio_to_video.py" if mode == "multi_ai2v" else "run_demo_avatar_single_audio_to_video.py"
    args = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=1",
        script,
        "--context_parallel_size=1",
        f"--checkpoint_dir={CFG.project / 'weights' / 'LongCat-Video-Avatar-1.6'}",
        f"--input_json={job_dir(job_id) / 'input.json'}",
        f"--output_dir={job_dir(job_id) / 'outputs'}",
        "--model_type=avatar-v1.6",
        f"--resolution={options['resolution']}",
        f"--num_segments={options['num_segments']}",
        f"--num_inference_steps={options['num_inference_steps']}",
        f"--ref_img_index={options['ref_img_index']}",
        f"--mask_frame_range={options['mask_frame_range']}",
        f"--text_guidance_scale={options['text_guidance_scale']}",
        f"--audio_guidance_scale={options['audio_guidance_scale']}",
        f"--lora_path={options['lora_path']}",
        f"--lora_multiplier={options['lora_multiplier']}",
        f"--mix_steps={options['mix_steps']}",
        f"--mix_alpha={options['mix_alpha']}",
    ]
    if mode != "multi_ai2v":
        args.append(f"--stage_1={mode}")
    if options.get('segment_seconds') is not None:
        args.append(f"--segment_seconds={options['segment_seconds']}")
    for flag in ("use_distill", "use_int8", "use_fp8", "compile_dit", "compile_vae", "save_every_segment"):
        if options[flag]:
            args.append("--" + flag)
    return args


def _log_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class InferenceLogCollector:
    """Tee torchrun stdout/stderr, normalize tqdm CRs and persist per-step state.

    run.raw.log: exact original bytes (tqdm carriage returns preserved)
    run.log: timestamped, one record per line/denoising step; easy to grep/tail.
    No background inference task is run by the API itself: all capture completes
    before the worker marks a job finished.
    """

    def __init__(self, job_id: str, expected_segments: int):
        self.job_id = job_id
        self.expected_segments = expected_segments
        self.segment = 0
        self.step = 0
        self.total = 0
        self.last_step: tuple[int, int, int] | None = None
        self.pending = bytearray()
        self.raw_path = job_dir(job_id) / "run.raw.log"
        self.text_path = job_dir(job_id) / "run.log"
        self.errors: list[str] = []

    def emit(self, entry: str, log_stream) -> None:
        formatted = f"[{_log_time()}] [{self.job_id[:8]}] {entry}\n"
        log_stream.write(formatted.encode("utf-8", "replace"))
        log_stream.flush()
        # Also display it in journalctl or the interactive API terminal.
        os.write(1, formatted.encode("utf-8", "replace"))

    def _consume_line(self, chunk: bytes, log_stream) -> None:
        line = ANSI_ESCAPE_RE.sub("", chunk.decode("utf-8", "replace")).strip()
        if not line:
            return
        match = RE_SEG.search(line)
        if match:
            self.segment = int(match.group(1))
            self.step, self.total = 0, 0
            with db() as con:
                con.execute("UPDATE jobs SET current_segment=?, denoising_step=0, "
                            "denoising_steps_total=0, denoising_percent=0, last_progress_at=? "
                            "WHERE id=?", (self.segment, now(), self.job_id))
            self.emit(line, log_stream)
            return

        match = RE_DENOISE.search(line)
        if match:
            percent, step, total = map(int, match.groups())
            if total <= 0:
                self.emit(line, log_stream)
                return
            if not self.segment:
                self.segment = 1
            progress_key = (self.segment, step, total)
            if progress_key == self.last_step:
                return
            self.last_step = progress_key
            self.step, self.total = step, total
            overall = min(0.98, 0.02 + 0.95 * (
                (self.segment - 1 + min(1.0, step / total)) / max(1, self.expected_segments)
            ))
            with db() as con:
                con.execute("""UPDATE jobs SET current_segment=?, denoising_step=?,
                    denoising_steps_total=?, denoising_percent=?, progress=MAX(progress, ?),
                    last_progress_at=? WHERE id=? AND status IN ('running','cancelling')""",
                    (self.segment, step, total, round(100 * step / total, 1),
                     overall, now(), self.job_id))
            # Preserve original tqdm text: speed, elapsed, ETA, batch progress.
            self.emit(f"[segment {self.segment}/{self.expected_segments}] {line}", log_stream)
            return

        if re.search(r"Traceback|Error|Exception|Failed|out of memory", line, re.I):
            self.errors.append(line)
            self.errors = self.errors[-20:]
        self.emit(line, log_stream)

    def receive(self, data: bytes, log_stream) -> None:
        self.pending.extend(data)
        while True:
            cr = self.pending.find(b"\r")
            lf = self.pending.find(b"\n")
            candidates = [i for i in (cr, lf) if i >= 0]
            if not candidates:
                # An unbounded line must not exhaust RAM (e.g. binary text on stderr).
                if len(self.pending) > 1024 * 1024:
                    self._consume_line(bytes(self.pending[:1024 * 1024]), log_stream)
                    del self.pending[:1024 * 1024]
                break
            index = min(candidates)
            line = bytes(self.pending[:index])
            del self.pending[:index + 1]
            self._consume_line(line, log_stream)

    def finish(self, log_stream) -> None:
        if self.pending:
            self._consume_line(bytes(self.pending), log_stream)
            self.pending.clear()

    def capture(self, pipe) -> None:
        with self.raw_path.open("ab", buffering=0) as raw, self.text_path.open("ab", buffering=0) as readable:
            self.emit("torchrun output capture started (full raw output: run.raw.log)", readable)
            try:
                while True:
                    data = pipe.read(8192)
                    if not data:
                        break
                    raw.write(data)
                    self.receive(data, readable)
            except Exception as exc:
                self.emit(f"LOG CAPTURE ERROR: {type(exc).__name__}: {exc}", readable)
                self.errors.append(f"log capture failed: {exc}")
            finally:
                self.finish(readable)
                pipe.close()


def signal_tree(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


class Worker:
    def __init__(self):
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self.loop, name="longcat-gpu-worker", daemon=True)
        self.thread.start()

    def shutdown(self) -> None:
        self.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=20)

    def pop(self) -> sqlite3.Row | None:
        with db() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
            if row:
                con.execute("UPDATE jobs SET status='running', started_at=?, progress=0.01 WHERE id=?",
                            (now(), row["id"]))
            return row

    def loop(self) -> None:
        while not self.stop.is_set():
            job = self.pop()
            if job:
                try:
                    self.run(job)
                except Exception as exc:
                    with db() as con:
                        con.execute("UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
                                    (f"worker error: {exc}", now(), job["id"]))
            else:
                self.wake.wait(1)
                self.wake.clear()

    def run(self, job: sqlite3.Row) -> None:
        job_id = job["id"]
        mode = job["mode"]
        options = json.loads(job["params_json"])
        jd = job_dir(job_id)
        script = CFG.project / ("run_demo_avatar_multi_audio_to_video.py" if mode == "multi_ai2v" else "run_demo_avatar_single_audio_to_video.py")
        if not script.is_file():
            raise RuntimeError(f"Official inference script not found: {script}")
        checkpoint = CFG.project / "weights/LongCat-Video-Avatar-1.6"
        if not checkpoint.is_dir():
            raise RuntimeError(f"Checkpoint not found: {checkpoint}")
        cmd = build_command(job_id, mode, options)
        collector = InferenceLogCollector(job_id, int(options["num_segments"]))
        # Pipes allow the API to print every tqdm step and every traceback line
        # immediately, while retaining exact original output in run.raw.log.
        proc = subprocess.Popen(
            cmd, cwd=CFG.project, env=cuda_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0, start_new_session=True,
        )
        assert proc.stdout is not None
        capture_thread = threading.Thread(
            target=collector.capture, args=(proc.stdout,),
            name=f"longcat-log-{job_id[:8]}", daemon=True,
        )
        capture_thread.start()
        with db() as con:
            con.execute("UPDATE jobs SET pid=? WHERE id=?", (proc.pid, job_id))
        cancel_at: float | None = None
        killed = False
        while proc.poll() is None:
            with db() as con:
                current = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if self.stop.is_set() or (current and current["status"] == "cancelling"):
                if cancel_at is None:
                    signal_tree(proc.pid, signal.SIGTERM)
                    cancel_at = time.monotonic()
                elif time.monotonic() - cancel_at > 8 and not killed:
                    signal_tree(proc.pid, signal.SIGKILL)
                    killed = True
            time.sleep(0.25)
        rc = proc.wait()
        capture_thread.join(timeout=15)
        if capture_thread.is_alive():
            # Child/grandchild can inherit the pipe. Do not mark the log complete
            # without signaling that output capture may be incomplete.
            collector.errors.append("log capture thread still active after torchrun exited")
        with db() as con:
            state = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()["status"]
        if state == "cancelling" or self.stop.is_set():
            new_state, err = ("cancelled", "cancelled by user") if state == "cancelling" else ("failed", "API shutdown interrupted inference")
        elif rc != 0:
            detail = collector.errors[-1] if collector.errors else "see run.log"
            new_state, err = "failed", f"torchrun exit={rc}; {detail[:400]}"
        elif not final_filename(job):
            new_state, err = "failed", "torchrun finished but expected MP4 file is missing"
        else:
            new_state, err = "succeeded", None
        with db() as con:
            con.execute("UPDATE jobs SET status=?, error=?, return_code=?, finished_at=?, progress=? WHERE id=?",
                        (new_state, err, rc, now(), 1.0 if new_state == "succeeded" else
                         get_row(job_id)["progress"], job_id))
        print(f"[{_log_time()}] [{job_id[:8]}] FINAL status={new_state} exit={rc} error={err}", flush=True)


class ResidentManager:
    """Supervise one independent GPU process while keeping the FastAPI lightweight."""

    def __init__(self):
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.thread: threading.Thread | None = None
        self.child: subprocess.Popen | None = None
        self._cancel_since: dict[str, float] = {}
        self._cancel_killed = False
        if not math.isfinite(CFG.cancel_timeout_seconds) or CFG.cancel_timeout_seconds <= 0:
            raise ValueError('LONGCAT_CANCEL_TIMEOUT_SECONDS must be positive and finite')

    def check_cancellations(self):
        child = self.child
        if child is None or child.poll() is not None or self._cancel_killed:
            return
        # Serialize the last status check and signal with job completion/pop.
        # A timeout must never kill a worker that has already started the next job.
        with db() as con:
            con.execute('BEGIN IMMEDIATE')
            cancel_ids = {r[0] for r in con.execute(
                "SELECT id FROM jobs WHERE status='cancelling' AND pid=?", (child.pid,))}
            self._cancel_since = {jid: started for jid, started in self._cancel_since.items()
                                  if jid in cancel_ids}
            for jid in cancel_ids:
                if jid not in self._cancel_since:
                    # Even a failed command write must eventually hit the deadline.
                    self._cancel_since[jid] = time.monotonic()
                    # SIGUSR1 is only a wakeup; the worker verifies the command's
                    # PID and job ID before interrupting inference.
                    command = CFG.data_dir / f'resident_cancel_{child.pid}.json'
                    temp = command.with_suffix('.tmp')
                    temp.write_text(json.dumps({'pid': child.pid, 'job_id': jid}), encoding='utf-8')
                    os.replace(temp, command)
                    os.kill(child.pid, signal.SIGUSR1)
                elif time.monotonic() - self._cancel_since[jid] >= CFG.cancel_timeout_seconds:
                    print(f'[RESIDENT] Cancellation timed out for {jid}; killing own worker PID={child.pid}', flush=True)
                    child.kill()
                    self._cancel_killed = True
                    break

    def finish_exited_worker(self):
        child = self.child
        if child is None or child.poll() is None:
            return
        # Reconcile only after process exit, before spawning another worker.
        with db() as con:
            con.execute("""UPDATE jobs SET
                status=CASE WHEN status='cancelling' THEN 'cancelled' ELSE 'failed' END,
                error=CASE WHEN status='cancelling' THEN ? ELSE ? END,
                return_code=?, finished_at=?, pid=NULL
                WHERE pid=? AND status IN ('running','cancelling')""",
                ('Cancellation timed out; resident worker killed' if self._cancel_killed else
                 'Cancelled; resident worker exited before completing cancellation',
                 'Resident worker died before job completion; inspect run.log',
                 child.returncode, now(), child.pid))
        (CFG.data_dir / f'resident_cancel_{child.pid}.json').unlink(missing_ok=True)

    def start(self):
        self.thread = threading.Thread(target=self.monitor, name='resident-supervisor', daemon=True)
        self.thread.start()

    def monitor(self):
        restarts = 0
        while not self.stop.is_set():
            if self.child is None or self.child.poll() is not None:
                if self.child is not None:
                    self.finish_exited_worker()
                    print(f'[RESIDENT] Worker exited rc={self.child.returncode}; reloading model', flush=True)
                    restarts += 1
                if self.stop.wait(min(20, 2 * restarts) if restarts else 0):
                    break
                env = cuda_env()
                env['PYTHONPATH'] = str(CFG.project / 'api_service') + os.pathsep + env.get('PYTHONPATH', '')
                env['LONGCAT_DATA_DIR'] = str(CFG.data_dir)
                env['LONGCAT_PROJECT_DIR'] = str(CFG.project)
                self.child = subprocess.Popen(
                    [sys.executable, '-u', '-m', 'avatar_api.resident_worker'],
                    cwd=CFG.project, env=env, start_new_session=True,
                )
                self._cancel_since.clear()
                self._cancel_killed = False
                print(f'[RESIDENT] Worker PID={self.child.pid}; loading model', flush=True)
            if self.child and self.child.poll() is None:
                try:
                    self.check_cancellations()
                except (OSError, sqlite3.Error) as exc:
                    print(f'[RESIDENT] Cancellation check failed: {exc}', flush=True)
            self.wake.wait(0.4)
            self.wake.clear()

    def shutdown(self):
        self.stop.set()
        self.wake.set()
        # Join before reading self.child: monitor may still be in Popen.
        if self.thread:
            self.thread.join()
        child = self.child
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                # Only a child process we created, never arbitrary GPU processes.
                print('[RESIDENT] Worker did not stop; sending SIGKILL to own child', flush=True)
                child.kill()
                child.wait(timeout=10)

    def model_state(self):
        child = self.child
        base = {'execution_mode': 'resident', 'worker_pid': child.pid if child else None,
                'model_loaded': False, 'worker_state': 'starting'}
        state_file = CFG.data_dir / 'resident_state.json'
        if child and child.poll() is None and state_file.exists():
            try:
                val = json.loads(state_file.read_text())
                if val.get('pid') == child.pid:
                    base['worker_state'] = val.get('state', 'unknown')
                    base['model_loaded'] = base['worker_state'] in ('ready', 'running')
                    base['current_job'] = val.get('current_job')
                    base['error'] = val.get('error')
            except (ValueError, OSError):
                pass
        return base


WORKER = ResidentManager() if CFG.execution_mode == 'resident' else Worker()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Acquire ownership before schema migration or recovery can touch task rows.
    with queue_owner(CFG.data_dir):
        await run_in_threadpool(recover_resident, CFG.data_dir)
        init_db()
        recover_jobs()
        try:
            WORKER.start()
            yield
        finally:
            await run_in_threadpool(WORKER.shutdown)


app = FastAPI(title="LongCat-Video-Avatar 1.6 API", version="2.0.0", lifespan=lifespan,
              description="Single-H20 asynchronous API wrapping the official LongCat Avatar 1.6 scripts")


@app.get("/healthz")
def healthz():
    base = {"status": "ok" if WORKER.thread and WORKER.thread.is_alive() else "starting",
            "model": "LongCat-Video-Avatar-1.6", "gpu": CFG.gpu}
    if CFG.execution_mode == 'resident' and hasattr(WORKER, 'model_state'):
        base.update(WORKER.model_state())
    else:
        base.update({"execution_mode": "isolated", "model_loaded": False})
    return base


@app.get("/v1/models")
def models():
    return {"data": [{"id": "LongCat-Video-Avatar-1.6", "gpu": CFG.gpu,
                      "modes": ["ai2v", "at2v", "multi_ai2v"],
                      "audio_types": ["para", "add"],
                      "resolutions": ["480p", "720p"],
                      "quantization": ["bf16", "int8", "fp8_ffn"],
                      "long_video": True, "fps": 25, "gpu_concurrency": 1,
                      "execution_mode": CFG.execution_mode}]}


@app.post("/v1/generations", status_code=202)
async def create_generation(
    prompt: Annotated[str, Form(min_length=1, max_length=5000)],
    mode: Annotated[Literal["ai2v", "at2v", "multi_ai2v"], Form()] = "ai2v",
    image: UploadFile | None = File(None),
    audio_person1: UploadFile | None = File(None),
    audio_person2: UploadFile | None = File(None),
    audio_type: Annotated[Literal["para", "add"], Form()] = "para",
    bbox: str | None = Form(None),
    resolution: Annotated[Literal["480p", "720p"], Form()] = "480p",
    num_segments: Annotated[int, Form(ge=1, le=240)] = 1,
    segment_seconds: Annotated[float | None, Form(
        ge=MIN_SEGMENT_SECONDS, le=MAX_SEGMENT_SECONDS, allow_inf_nan=False)] = None,
    auto_segments: bool = Form(False),
    save_every_segment: bool = Form(False),
    use_distill: bool = Form(True),
    mix_steps: Annotated[int, Form(ge=0, le=8)] = 4,
    mix_alpha: Annotated[float, Form(ge=0.0, le=1.0)] = 1.0,
    lora_path: Annotated[Literal["loraA/lora.safetensors", "loraB/lora.safetensors"], Form()] = "loraB/lora.safetensors",
    lora_multiplier: Annotated[float, Form(ge=0.0, le=2.0)] = 0.8,
    num_inference_steps: Annotated[int, Form(ge=1, le=100)] = 50,
    text_guidance_scale: Annotated[float, Form(ge=0.0, le=30.0)] = 4.0,
    audio_guidance_scale: Annotated[float, Form(ge=0.0, le=30.0)] = 4.0,
    ref_img_index: Annotated[int, Form(ge=0, le=92)] = 10,
    mask_frame_range: Annotated[int, Form(ge=0, le=92)] = 0,
    use_int8: bool | None = Form(None),
    use_fp8: bool | None = Form(None),
    compile_dit: bool | None = Form(None),
    compile_vae: bool | None = Form(None),
):
    if not audio_person1 and not (mode == "multi_ai2v" and audio_person2):
        raise HTTPException(422, "audio_person1 required except multi_ai2v with audio_person2")
    if mode != "multi_ai2v" and audio_person2 is not None:
        raise HTTPException(422, "audio_person2 is only supported in multi_ai2v")
    if mode in ("ai2v", "multi_ai2v") and image is None:
        raise HTTPException(422, "image is required for ai2v/multi_ai2v")
    if mode == "at2v" and image is not None:
        raise HTTPException(422, "at2v does not accept image; use ai2v")
    if mode != "multi_ai2v" and bbox:
        raise HTTPException(422, "bbox is supported for multi_ai2v only")
    if CFG.execution_mode == 'resident':
        profile = {
            'use_distill': os.getenv('LONGCAT_RESIDENT_USE_DISTILL', 'true').lower() in ('true','1','yes'),
            'use_int8': os.getenv('LONGCAT_RESIDENT_USE_INT8', 'false').lower() in ('true','1','yes'),
            'use_fp8': os.getenv('LONGCAT_RESIDENT_USE_FP8', 'false').lower() in ('true','1','yes'),
            'compile_dit': os.getenv('LONGCAT_RESIDENT_COMPILE_DIT', 'false').lower() in ('true','1','yes'),
            'compile_vae': os.getenv('LONGCAT_RESIDENT_COMPILE_VAE', 'false').lower() in ('true','1','yes'),
        }
        # Omission follows the loaded model; explicit false must remain false.
        if use_int8 is None:
            use_int8 = profile['use_int8']
        if use_fp8 is None:
            use_fp8 = profile['use_fp8']
        if compile_dit is None:
            compile_dit = profile['compile_dit']
        if compile_vae is None:
            compile_vae = profile['compile_vae']
        request_profile = {
            'use_distill': use_distill,
            'use_int8': use_int8,
            'use_fp8': use_fp8,
            'compile_dit': compile_dit,
            'compile_vae': compile_vae,
        }
        mismatch = [name for name, expected in profile.items()
                    if request_profile[name] != expected]
        if mismatch:
            raise HTTPException(422, f"Resident model uses a fixed startup profile; request mismatch: {mismatch}. "
                                      "Set LONGCAT_RESIDENT_* and restart, or use LONGCAT_EXECUTION_MODE=isolated")
        if use_distill and mix_steps == 0:
            raise HTTPException(422, 'Resident mixed-LoRA profile requires mix_steps >= 1; '
                                     'for static LoRA merging use isolated mode')
        if use_distill and lora_path != 'loraB/lora.safetensors':
            raise HTTPException(422, 'Resident mixed-LoRA mode uses preloaded loraA/loraB; lora_path must be loraB')
    else:
        # Isolated jobs keep their existing BF16 default.
        use_int8 = False if use_int8 is None else use_int8
        use_fp8 = False if use_fp8 is None else use_fp8
        compile_dit = False if compile_dit is None else compile_dit
        compile_vae = False if compile_vae is None else compile_vae
    if use_int8 and use_fp8:
        raise HTTPException(422, "use_int8 and use_fp8 are mutually exclusive")
    if not use_distill and mix_steps:
        raise HTTPException(422, "mix_steps > 0 requires use_distill=true; set mix_steps=0 otherwise")
    if use_int8 and not (CFG.project / "weights/LongCat-Video-Avatar-1.6/base_model_int8").exists():
        raise HTTPException(422, "INT8 weights absent: download base_model_int8 first")
    num_frames = frames_for_seconds(segment_seconds)
    if ref_img_index >= num_frames or mask_frame_range >= num_frames:
        raise HTTPException(422, "ref_img_index and mask_frame_range must be smaller than segment frame count")
    if num_segments > CFG.max_segments:
        raise HTTPException(422, f"num_segments exceeds configured limit {CFG.max_segments}")
    parsed_bbox = validate_bbox(bbox) if mode == "multi_ai2v" else None
    with db() as con:
        queued = con.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling')").fetchone()[0]
        if queued >= CFG.max_queue:
            raise HTTPException(429, "Job queue is full")

    jid = str(uuid.uuid4())
    jd = job_dir(jid)
    (jd / "inputs").mkdir(parents=True, exist_ok=False)
    (jd / "outputs").mkdir(parents=True, exist_ok=True)
    data = {"prompt": prompt, "cond_audio": {}}
    durations = {}
    try:
        if image:
            suffix = Path(image.filename or "").suffix.lower()
            p = jd / "inputs" / ("image" + suffix)
            await save_upload(image, p, VIDEO_SUFFIXES, CFG.max_image_mb * 1024 * 1024)
            size = await run_in_threadpool(check_image, p)
            check_bbox_bounds(parsed_bbox, size)
            data["cond_image"] = str(p)
        for key, upload in (("person1", audio_person1), ("person2", audio_person2)):
            if upload is None:
                continue
            suffix = Path(upload.filename or "").suffix.lower()
            p = jd / "inputs" / (key + suffix)
            await save_upload(upload, p, AUDIO_SUFFIXES, CFG.max_audio_mb * 1024 * 1024)
            durations[key] = await run_in_threadpool(audio_duration, p)
            data["cond_audio"][key] = str(p)
        if mode == "multi_ai2v":
            data["audio_type"] = audio_type
            if parsed_bbox is not None:
                data["bbox"] = parsed_bbox
        if auto_segments:
            if mode == "multi_ai2v" and audio_type == "add":
                duration = sum(durations.values())
            elif mode == "multi_ai2v" and len(durations) == 2:
                duration = min(durations.values())
            else:
                duration = max(durations.values())
            num_segments = segments_for_seconds(duration, num_frames)
            if num_segments > CFG.max_segments:
                raise HTTPException(422, f"audio needs {num_segments} segments, over limit {CFG.max_segments}")
        options = {
            "resolution": resolution, "num_segments": num_segments, "save_every_segment": save_every_segment,
            "segment_seconds": segment_seconds, "num_frames": num_frames,
            "effective_segment_seconds": num_frames / 25,
            "continuation_seconds": (num_frames - 13) / 25,
            "auto_segments": auto_segments, "use_distill": use_distill,
            "mix_steps": mix_steps, "mix_alpha": mix_alpha, "lora_path": lora_path, "lora_multiplier": lora_multiplier,
            "num_inference_steps": num_inference_steps, "effective_steps": 8 if use_distill else num_inference_steps,
            "text_guidance_scale": text_guidance_scale, "audio_guidance_scale": audio_guidance_scale,
            "ref_img_index": ref_img_index, "mask_frame_range": mask_frame_range,
            "use_int8": use_int8, "use_fp8": use_fp8, "compile_dit": compile_dit,
            "compile_vae": compile_vae, "audio_type": audio_type if mode == "multi_ai2v" else None,
            "input_audio_seconds": durations,
        }
        (jd / "input.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        with db() as con:
            con.execute("BEGIN IMMEDIATE")
            queued = con.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling')").fetchone()[0]
            if queued >= CFG.max_queue:
                raise HTTPException(429, "Job queue is full")
            con.execute("INSERT INTO jobs (id, mode, status, created_at, num_segments, params_json) VALUES (?,?,?,?,?,?)",
                        (jid, mode, "queued", now(), num_segments, json.dumps(options)))
        WORKER.wake.set()
        return response_job(get_row(jid))
    except Exception:
        shutil.rmtree(jd, ignore_errors=True)
        raise


@app.get("/v1/generations")
def list_jobs(limit: int = 20):
    if not 1 <= limit <= 100:
        raise HTTPException(422, "limit must be between 1 and 100")
    with db() as con:
        rows = con.execute("SELECT * FROM jobs ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    return {"data": [response_job(r) for r in rows]}


@app.get("/v1/generations/{job_id}")
def get_generation(job_id: str):
    return response_job(get_row(job_id))


@app.get("/v1/generations/{job_id}/videos")
def list_videos(job_id: str):
    get_row(job_id)
    return {"data": [{"name": fn, "url": f"/v1/generations/{job_id}/videos/{fn}"} for fn in output_files(job_id)]}


@app.get("/v1/generations/{job_id}/videos/{filename}")
def get_video_file(job_id: str, filename: str):
    get_row(job_id)
    if filename not in output_files(job_id):
        raise HTTPException(404, "video not found")
    return FileResponse(job_dir(job_id) / "outputs" / filename, media_type="video/mp4", filename=filename)


@app.get("/v1/generations/{job_id}/video")
def get_final_video(job_id: str):
    r = get_row(job_id)
    if r["status"] != "succeeded":
        raise HTTPException(409, f"job is {r['status']}, not succeeded")
    name = final_filename(r)
    if name is None:
        raise HTTPException(404, "final video not found")
    return FileResponse(job_dir(job_id) / "outputs" / name, media_type="video/mp4", filename=f"{job_id}.mp4")


def _log_path(job_id: str, raw: bool = False) -> Path:
    return job_dir(job_id) / ("run.raw.log" if raw else "run.log")


@app.get("/v1/generations/{job_id}/logs", response_class=PlainTextResponse)
def get_logs(job_id: str, tail: int = 200, raw: bool = False):
    get_row(job_id)
    tail = max(1, min(tail, 2000))
    path = _log_path(job_id, raw=raw)
    if not path.is_file():
        return "No logs yet\n"
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 1024 * 1024))
        data = f.read().decode("utf-8", "replace")
    if raw:
        return data  # Includes CR characters from native tqdm output.
    return "\n".join(data.splitlines()[-tail:]) + "\n"


@app.get("/v1/generations/{job_id}/logs/stream")
def stream_logs(job_id: str):
    get_row(job_id)

    def events():
        offset = 0
        while True:
            path = _log_path(job_id)
            if path.is_file():
                with path.open("rb") as f:
                    if f.seek(0, os.SEEK_END) < offset:
                        offset = 0
                    f.seek(offset)
                    data = f.read()
                    offset = f.tell()
                if data:
                    for line in data.decode("utf-8", "replace").splitlines():
                        yield "data: " + json.dumps({"line": line}, ensure_ascii=False) + "\n\n"
            state = get_row(job_id)["status"]
            if state in ("succeeded", "failed", "cancelled"):
                yield "event: complete\ndata: " + json.dumps({"status": state}) + "\n\n"
                return
            yield ": heartbeat\n\n"
            time.sleep(0.5)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/v1/generations/{job_id}/cancel")
def cancel(job_id: str):
    get_row(job_id)  # Validate UUID and existence.
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        r = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if r is None:
            raise HTTPException(404, "job not found")
        if r["status"] == "queued":
            con.execute("UPDATE jobs SET status='cancelled', finished_at=?, error='cancelled before start' WHERE id=?",
                        (now(), job_id))
        elif r["status"] == "running":
            con.execute("UPDATE jobs SET status='cancelling' WHERE id=?", (job_id,))
        elif r["status"] in ("cancelled", "cancelling"):
            pass
        else:
            raise HTTPException(409, f"job already {r['status']}")
    WORKER.wake.set()
    return response_job(get_row(job_id))


@app.delete("/v1/generations/{job_id}")
def delete_job(job_id: str):
    get_row(job_id)  # Validate UUID and existence.
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        r = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if r is None:
            raise HTTPException(404, "job not found")
        if r["status"] in ("running", "cancelling"):
            raise HTTPException(409, "cancel running job first, then delete")
        con.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
    return {"id": job_id, "deleted": True}
