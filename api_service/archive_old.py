"""Archive obsolete deployment artifacts, preserving relative paths.

Usage: python api_service/archive_old.py [--dry-run]
Stop the API first on Linux. We never archive weights, assets, job data,
runtime logs, active source, startup scripts, or the current review-fixes ZIP.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


def candidates(project: Path) -> list[Path]:
    found = []
    for pattern in (
        'longcat_avatar16_api_*.zip', 'api_service.bak.*',
        'api_service.backup.*', 'api_service.failed.*',
        'outputs_avatar*', 'longcat_avatar_fa3.mp4', 'longcat_long.mp4',
        'README_UPGRADE.md', '__pycache__', '.pytest_cache',
    ):
        found.extend(project.glob(pattern))
    # Search only source trees, never weights, runtime data, or the old archive.
    for tree in ('api_service', 'longcat_video'):
        base = project / tree
        if base.is_symlink():
            continue
        for current, dirs, files in os.walk(base, followlinks=False):
            for name in dirs[:]:
                path = Path(current) / name
                if path.is_symlink():
                    dirs.remove(name)
                elif name in ('__pycache__', '.pytest_cache'):
                    found.append(path)
                    dirs.remove(name)
            for name in files:
                if '.bak.' in name or name.endswith(('.bak', '.pyc', '.pyo')):
                    found.append(Path(current) / name)
    selected = []
    for path in sorted(set(found), key=lambda p: (len(p.parts), str(p))):
        if path.is_symlink() or not path.resolve().is_relative_to(project):
            raise RuntimeError(f'Refusing to archive a symlink or external path: {path}')
        if not any(parent in selected for parent in path.parents):
            selected.append(path)
    return selected


@contextlib.contextmanager
def stopped_service(project: Path):
    # Windows checkout cannot run this Linux GPU service. On Linux, hold both
    # locks throughout the move to prevent startup racing with archiving.
    with contextlib.ExitStack() as stack:
        if os.name == 'posix':
            import fcntl
            data_dir = Path(os.getenv('LONGCAT_DATA_DIR', str(project / 'api_data')))
            if data_dir.exists():
                for name in ('worker.lock', 'gpu_worker.lock'):
                    lock = stack.enter_context((data_dir / name).open('a+'))
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError(f'{name} is held; stop the API and GPU worker first') from exc
        yield


def archive(project: Path, *, dry_run: bool = False) -> Path | None:
    project = project.resolve(strict=True)
    if not (project / 'api_service/avatar_api/app.py').is_file():
        raise RuntimeError('Not a LongCat API project directory')
    with stopped_service(project):
        paths = candidates(project)
        if not paths:
            print('No obsolete artifacts to archive.')
            return None
        for path in paths:
            print(path.relative_to(project).as_posix())
        if dry_run:
            return None
        destination = project / 'old' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        # Verify all absolute sources and destinations before the first move.
        if not destination.resolve().is_relative_to(project):
            raise RuntimeError('Archive destination escapes project directory')
        for path in paths:
            target = destination / path.relative_to(project)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError(f'Archive target escapes destination: {target}')
        destination.mkdir(parents=True, exist_ok=False)
        manifest = {
            'created_at': datetime.now().astimezone().isoformat(),
            'project': str(project),
            'entries': [{'path': path.relative_to(project).as_posix(), 'moved': False} for path in paths],
        }
        manifest_path = destination / 'manifest.json'
        def save_manifest():
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        save_manifest()
        for path, entry in zip(paths, manifest['entries']):
            target = destination / path.relative_to(project)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
            entry['moved'] = True
            save_manifest()
        print(f'Archived {len(paths)} entries to {destination}')
        return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        archive(args.project, dry_run=args.dry_run)
    except (OSError, RuntimeError) as exc:
        print(f'Archive failed: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
