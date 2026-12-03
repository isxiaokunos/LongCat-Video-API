#!/usr/bin/env python3
"""Idempotent compatibility patch for LongCat Avatar + Astral FA3 (tensor return).

Patch scope:
  avatar/attention.py: two FA3 dense calls must not unpack a Tensor.
  modules/attention.py: FA3 MultiHeadCrossAttention varlen call must not index [0].
No changes to the FA2 path or to model weights. Patching happens BEFORE API starts.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path


class CompatibilityError(RuntimeError):
    pass


def _module_paths(project: Path) -> tuple[Path, Path, Path]:
    model_folder = ('base_model_int8' if os.getenv('LONGCAT_RESIDENT_USE_INT8', 'false').lower()
                    in ('true', '1', 'yes') else 'base_model')
    return (
        project / 'longcat_video/modules/avatar/attention.py',
        project / 'longcat_video/modules/attention.py',
        project / 'weights/LongCat-Video-Avatar-1.6' / model_folder / 'config.json',
    )


def _update_avatar_attention(s: str) -> tuple[str, str]:
    """Patch only FA3 blocks, never touch the FA2 `x = flash_attn_func` calls."""
    old = 'x, *_ = flash_attn_func('
    new = 'x = flash_attn_func('
    sections = []
    for m in re.finditer(r'(?m)^[ \t]*(?:if|elif) self\.enable_flashattn3:[ \t]*$', s):
        next_fa2 = s.find('elif self.enable_flashattn2:', m.end())
        if next_fa2 < 0:
            raise CompatibilityError('avatar/attention.py: FA3 block without FA2 fallback')
        block = s[m.start():next_fa2]
        if 'from flash_attn_interface import flash_attn_func' not in block:
            continue
        a, b = block.count(old), block.count(new)
        if a + b != 1:
            raise CompatibilityError(f'avatar/attention.py: FA3 call mismatch old={a} new={b}')
        sections.append((m.start(), next_fa2, block, a))
    if len(sections) != 2:
        raise CompatibilityError(f'avatar/attention.py: expected 2 FA3 dense branches, got {len(sections)}')
    out = s
    replacements = 0
    for start, end, block, old_count in reversed(sections):
        out = out[:start] + block.replace(old, new) + out[end:]
        replacements += old_count
    return out, f'FA3 dense fixes: {replacements} applied, {2-replacements} already present'


def _update_generic_cross(s: str) -> tuple[str, str]:
    marker = 'class MultiHeadCrossAttention'
    if s.count(marker) != 1:
        raise CompatibilityError('modules/attention.py: cannot uniquely locate MultiHeadCrossAttention')
    start = s.index(marker)
    try:
        fa3 = s.index('if self.enable_flashattn3:', start)
        fa2 = s.index('elif self.enable_flashattn2:', fa3)
    except ValueError as exc:
        raise CompatibilityError('modules/attention.py: expected FA3 and FA2 branches missing') from exc
    block = s[fa3:fa2]
    if block.count('x = flash_attn_varlen_func(') != 1:
        raise CompatibilityError('modules/attention.py: expected exactly one FA3 varlen call')
    bad = re.compile(r'(?m)^(?P<indent>[ \t]*)\)\[0\][ \t]*$')
    matches = list(bad.finditer(block))
    if len(matches) > 1:
        raise CompatibilityError('modules/attention.py: ambiguous FA3 index removals')
    if matches:
        m = matches[0]
        indent = m.group('indent')
        # Accept both FA3 Tensor result and possible tuple result on other builds.
        replacement = (
            f'{indent})\n'
            f'{indent}if isinstance(x, (tuple, list)):\n'
            f'{indent}    x = x[0]'
        )
        block = bad.sub(lambda _: replacement, block, count=1)
        status = 'FA3 varlen [0] removed'
    else:
        if re.search(r'(?m)^\s*\)\s*$', block) is None:
            raise CompatibilityError('modules/attention.py: FA3 varlen return pattern unrecognized')
        status = 'FA3 varlen already patched'
    if 'x = flash_attn_varlen_func(' not in s[fa2:] or 'from flash_attn import flash_attn_varlen_func' not in s[fa2:]:
        raise CompatibilityError('modules/attention.py: FA2 branch missing; refusing change')
    return s[:fa3] + block + s[fa2:], status


def _check_compat(av: str, generic: str) -> None:
    updated, _ = _update_avatar_attention(av)
    if updated != av:
        raise CompatibilityError('Avatar FA3 dense branch still unpacks a Tensor')
    start = generic.index('class MultiHeadCrossAttention')
    fa3 = generic.index('if self.enable_flashattn3:', start)
    fa2 = generic.index('elif self.enable_flashattn2:', fa3)
    block = generic[fa3:fa2]
    if re.search(r'\)\[0\]', block):
        raise CompatibilityError('Generic FA3 varlen still uses [0]')


def _atomic_write(p: Path, content: bytes) -> None:
    fd, temp = tempfile.mkstemp(prefix=f'.{p.name}.', suffix='.tmp', dir=p.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, p.stat().st_mode & 0o777)
        os.replace(temp, p)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _write_if_changed(p: Path, content: bytes) -> bool:
    before = p.read_bytes()
    if before == content:
        return False
    backup = p.with_name(p.name + '.pre_fa3_api.bak')
    if not backup.exists():
        with backup.open('xb') as f:
            f.write(before)
    _atomic_write(p, content)
    return True


def prepare(project: Path, backend: str, apply: bool, check_package: bool = True) -> list[str]:
    avatar_path, generic_path, config_path = _module_paths(project)
    for p in (avatar_path, generic_path, config_path):
        if not p.is_file():
            raise CompatibilityError(f'Required file missing: {p}')

    av_original = avatar_path.read_text(encoding='utf-8')
    gen_original = generic_path.read_text(encoding='utf-8')
    av_patched, av_note = _update_avatar_attention(av_original)
    gen_patched, gen_note = _update_generic_cross(gen_original)

    if backend == 'fa3':
        if check_package and importlib.util.find_spec('flash_attn_interface') is None:
            raise CompatibilityError('FA3 top-level flash_attn_interface missing in current Python environment')
        _check_compat(av_patched, gen_patched)
    elif backend != 'fa2':
        raise CompatibilityError('Backend must be fa2 or fa3')

    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    expected = (backend == 'fa3')
    if not apply and (cfg.get('enable_flashattn3') is not expected or
                      cfg.get('enable_flashattn2') is not (not expected)):
        raise CompatibilityError('Config backend mismatch')
    cfg['enable_flashattn3'] = expected
    cfg['enable_flashattn2'] = not expected
    new_conf = json.dumps(cfg, ensure_ascii=False, indent=2).encode('utf-8') + b'\n'
    # Pre-validate all files in memory; do not partially write invalid Python.
    compile(av_patched, str(avatar_path), 'exec')
    compile(gen_patched, str(generic_path), 'exec')

    if not apply:
        if backend == 'fa3' and (av_original != av_patched or gen_original != gen_patched):
            raise CompatibilityError('FA3 source patch not yet applied: run apply')
        return [f'{backend} ready: source and model configuration validated']

    result = []
    if backend == 'fa3':
        result.append(f'{avatar_path.relative_to(project)}: {av_note}; changed={_write_if_changed(avatar_path, av_patched.encode("utf-8"))}')
        result.append(f'{generic_path.relative_to(project)}: {gen_note}; changed={_write_if_changed(generic_path, gen_patched.encode("utf-8"))}')
    result.append(f'{config_path.relative_to(project)}: backend={backend}; changed={_write_if_changed(config_path, new_conf)}')
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description='LongCat Avatar FA3 fixes, idempotent and backed up')
    ap.add_argument('action', choices=['apply', 'check'])
    ap.add_argument('--project', type=Path, default=Path(os.getenv('LONGCAT_PROJECT_DIR', str(Path(__file__).resolve().parents[1]))))
    ap.add_argument('--backend', choices=['fa2', 'fa3'], default=os.getenv('LONGCAT_ATTENTION_BACKEND', 'fa2'))
    args = ap.parse_args()
    try:
        messages = prepare(args.project.resolve(), args.backend, apply=(args.action == 'apply'))
    except (CompatibilityError, ValueError, SyntaxError, OSError) as exc:
        print(f'[ERROR] FA3 compatibility preflight: {exc}', file=sys.stderr)
        return 2
    for msg in messages:
        print('[OK]', msg)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
