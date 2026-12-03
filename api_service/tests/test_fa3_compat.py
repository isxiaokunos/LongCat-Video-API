"""FA3 automatic patch must be idempotent and preserve FA2 branches."""
from __future__ import annotations

import importlib.util
import json
import pytest
from pathlib import Path


def _load_patch():
    script = Path(__file__).resolve().parents[1] / 'fa3_compat.py'
    spec = importlib.util.spec_from_file_location('fa3_compat_test_module', script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('int8', [False, True])
def test_fa3_compatible_patch_is_idempotent_and_switchable(tmp_path, monkeypatch, int8):
    monkeypatch.setenv('LONGCAT_RESIDENT_USE_INT8', str(int8).lower())
    patch = _load_patch()
    avatar = tmp_path / 'longcat_video/modules/avatar/attention.py'
    other = tmp_path / 'longcat_video/modules/attention.py'
    config = tmp_path / 'weights/LongCat-Video-Avatar-1.6' / ('base_model_int8' if int8 else 'base_model') / 'config.json'
    for p in (avatar, other, config):
        p.parent.mkdir(parents=True, exist_ok=True)
    avatar.write_text('''\
def dense_self(q, k, v):
    if self.enable_flashattn3:
        from flash_attn_interface import flash_attn_func
        x, *_ = flash_attn_func(q, k, v)
    elif self.enable_flashattn2:
        from flash_attn import flash_attn_func
        x = flash_attn_func(q, k, v)
    return x

def dense_cross(q, k, v):
    if self.enable_flashattn3:
        from flash_attn_interface import flash_attn_func
        x, *_ = flash_attn_func(q, k, v)
    elif self.enable_flashattn2:
        x = q
    return x
''')
    other.write_text('''\
class MultiHeadCrossAttention:
    def run(self, q, k, v):
        if self.enable_flashattn3:
            from flash_attn_interface import flash_attn_varlen_func
            x = flash_attn_varlen_func(
                q, k, v
            )[0]
        elif self.enable_flashattn2:
            from flash_attn import flash_attn_varlen_func
            x = flash_attn_varlen_func(q, k, v)
        return x
''')
    config.write_text(json.dumps({'enable_flashattn2': True, 'enable_flashattn3': False, 'other_field': 123}))
    patch.prepare(tmp_path, 'fa3', True, check_package=False)
    assert 'x, *_ = flash_attn_func' not in avatar.read_text()
    assert 'x = flash_attn_func' in avatar.read_text()
    assert 'if isinstance(x, (tuple, list))' in other.read_text()
    assert 'from flash_attn import flash_attn_varlen_func' in other.read_text()
    assert json.loads(config.read_text())['other_field'] == 123
    patched = (avatar.read_bytes(), other.read_bytes(), config.read_bytes())
    patch.prepare(tmp_path, 'fa3', True, check_package=False)
    assert patched == (avatar.read_bytes(), other.read_bytes(), config.read_bytes())
    patch.prepare(tmp_path, 'fa3', False, check_package=False)
    patch.prepare(tmp_path, 'fa2', True, check_package=False)
    assert json.loads(config.read_text())['enable_flashattn2'] is True
    assert (avatar.with_name(avatar.name + '.pre_fa3_api.bak')).is_file()
    assert (other.with_name(other.name + '.pre_fa3_api.bak')).is_file()

    # Checking a different backend must reject the on-disk configuration and
    # leave it untouched (previously prepare overwrote its in-memory copy first).
    before = config.read_bytes()
    with pytest.raises(patch.CompatibilityError, match='Config backend mismatch'):
        patch.prepare(tmp_path, 'fa3', False, check_package=False)
    assert config.read_bytes() == before
    patch.prepare(tmp_path, 'fa2', False, check_package=False)
    patch.prepare(tmp_path, 'fa3', True, check_package=False)
    with pytest.raises(patch.CompatibilityError, match='Config backend mismatch'):
        patch.prepare(tmp_path, 'fa2', False, check_package=False)
