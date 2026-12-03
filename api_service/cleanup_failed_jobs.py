"""Archive explicitly named failed jobs and remove their database records.

Stop the API and GPU worker first on Linux. Files, original rows, and a consistent
SQLite backup are retained under old/failed_jobs_<timestamp>. No model is loaded.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager, ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3


@contextmanager
def stopped_data(data_dir):
    with ExitStack() as stack:
        if os.name == 'posix':
            import fcntl
            for name in ('worker.lock', 'gpu_worker.lock'):
                lock = stack.enter_context((data_dir / name).open('a+'))
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f'{name} is held; stop API and GPU worker first') from exc
        yield


def cleanup(project, data_dir, job_ids, *, apply=False):
    project = Path(project).resolve(strict=True)
    data_dir = Path(data_dir).resolve(strict=True)
    if not (project / 'api_service/avatar_api/app.py').is_file():
        raise RuntimeError('Not a LongCat API project')
    ids = list(dict.fromkeys(job_ids))
    if not ids or any(not re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', jid) for jid in ids):
        raise ValueError('Provide explicit UUID job IDs')
    with stopped_data(data_dir), closing(sqlite3.connect(
            (data_dir / 'jobs.sqlite3').as_uri() + '?mode=rw', uri=True, timeout=30)) as con:
        con.row_factory = sqlite3.Row
        rows = []
        for jid in ids:
            row = con.execute('SELECT * FROM jobs WHERE id=?', (jid,)).fetchone()
            if row is None:
                print(f'SKIP already absent: {jid}')
                continue
            if row['status'] != 'failed':
                raise RuntimeError(f"Refusing {jid}: status={row['status']}, expected failed")
            rows.append(dict(row))
        sources = [data_dir / 'jobs' / row['id'] for row in rows]
        for source in sources:
            if source.is_symlink() or source.resolve() != source or not source.resolve().is_relative_to(data_dir):
                raise RuntimeError(f'Refusing symlinked or external job directory: {source}')
            if source.exists() and not source.is_dir():
                raise RuntimeError(f'Expected job directory: {source}')
            print(f'PLAN: {source.name}; files={source.exists()}')
        if not rows:
            print('No named failed jobs remain.')
            return None
        if not apply:
            print('Preview only. Add --apply to back up, archive, and remove these failed jobs.')
            return None
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        archive = project / 'old' / ('failed_jobs_' + stamp)
        if not archive.resolve().is_relative_to(project):
            raise RuntimeError('Archive destination escapes project')
        targets = [archive / 'jobs' / row['id'] for row in rows]
        for target in targets:
            if not target.resolve().is_relative_to(archive.resolve()):
                raise RuntimeError('Invalid archive target')
        # All absolute move paths have been checked before the first mutation.
        archive.mkdir(parents=True, exist_ok=False)
        with closing(sqlite3.connect(archive / 'jobs_before_cleanup.sqlite3')) as backup:
            con.backup(backup)
        manifest = {'created_at': datetime.now(timezone.utc).isoformat(),
                    'data_dir': str(data_dir), 'status': 'prepared', 'jobs': rows,
                    'directories_present': [s.exists() for s in sources]}

        def save_manifest():
            tmp = archive / 'manifest.json.tmp'
            tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(tmp, archive / 'manifest.json')

        save_manifest()
        moved = []
        committed = False
        try:
            con.execute('BEGIN IMMEDIATE')
            for row in rows:
                latest = con.execute('SELECT * FROM jobs WHERE id=?', (row['id'],)).fetchone()
                if latest is None or dict(latest) != row:
                    raise RuntimeError(f"Job changed before cleanup: {row['id']}")
            for row, source, target in zip(rows, sources, targets):
                if source.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Atomic rename; fail without copy/delete if filesystems differ.
                    source.rename(target)
                    moved.append((source, target))
                changed = con.execute("DELETE FROM jobs WHERE id=? AND status='failed'", (row['id'],)).rowcount
                if changed != 1:
                    raise RuntimeError(f"Failed to remove exactly one row: {row['id']}")
            con.commit()
            committed = True
            manifest['status'] = 'complete'
            save_manifest()
        except BaseException:
            if not committed:
                con.rollback()
                for source, target in reversed(moved):
                    target.rename(source)
                manifest['status'] = 'rolled_back'
                save_manifest()
            raise
        print(f'CLEANED: {len(rows)} failed jobs; archive: {archive}')
        print('Remaining failed jobs:', con.execute("SELECT count(*) FROM jobs WHERE status='failed'").fetchone()[0])
        return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job_ids', nargs='+')
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    data_dir = args.data_dir or Path(os.getenv('LONGCAT_DATA_DIR', str(args.project / 'api_data')))
    try:
        cleanup(args.project, data_dir, args.job_ids, apply=args.apply)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f'Cleanup refused: {exc}\n')


if __name__ == '__main__':
    main()
