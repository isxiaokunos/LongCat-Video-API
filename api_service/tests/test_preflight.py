"""First-clone model diagnostics must work before GPU packages are installed."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from preflight import AVATAR, BASE, check_weights


def write(path, content=b'model-data'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def complete_weights(project, int8=False):
    base, avatar = project / 'weights' / BASE, project / 'weights' / AVATAR
    for folder in (base / 'text_encoder', base / 'vae', avatar / 'whisper-large-v3',
                   avatar / ('base_model_int8' if int8 else 'base_model')):
        write(folder / 'config.json', b'{}')
        write(folder / 'model.safetensors.index.json',
              json.dumps({'weight_map': {'a': 'model-00001-of-00002.safetensors',
                                        'b': 'model-00002-of-00002.safetensors'}}).encode())
        for shard in ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'):
            write(folder / shard)
    for file in (base / 'tokenizer/tokenizer_config.json', base / 'tokenizer/special_tokens_map.json',
                 avatar / 'scheduler/scheduler_config.json', avatar / 'whisper-large-v3/preprocessor_config.json'):
        write(file, b'{}')
    for file in (base / 'tokenizer/spiece.model', avatar / 'vocal_separator/Kim_Vocal_2.onnx',
                 avatar / 'loraA/lora.safetensors', avatar / 'loraB/lora.safetensors'):
        write(file)
    return base, avatar


@pytest.mark.parametrize('int8', [False, True])
def test_complete_sharded_layout(tmp_path, int8):
    complete_weights(tmp_path, int8)
    assert check_weights(tmp_path, int8=int8) == []


def test_missing_shard_even_if_model_directory_exists(tmp_path):
    base, _ = complete_weights(tmp_path)
    shard = base / 'text_encoder/model-00002-of-00002.safetensors'
    shard.unlink()
    assert any(str(shard) in e for e in check_weights(tmp_path))


@pytest.mark.parametrize('content', [b'', b'version https://git-lfs.github.com/spec/v1\noid sha256:abc'])
def test_empty_or_lfs_lora_is_not_a_downloaded_model(tmp_path, content):
    _, avatar = complete_weights(tmp_path)
    path = avatar / 'loraB/lora.safetensors'
    path.write_bytes(content)
    assert any(str(path) in e for e in check_weights(tmp_path))


def test_unindexed_shards_rejected(tmp_path):
    base, _ = complete_weights(tmp_path)
    (base / 'vae/model.safetensors.index.json').unlink()
    assert any('model weights or shard index missing' in e for e in check_weights(tmp_path))


@pytest.mark.parametrize('mapping', [{}, {'a': '../outside'}, {'a': ['bad']}, {'a': 'a\\b'}])
def test_invalid_shard_index_is_reported(tmp_path, mapping):
    base, _ = complete_weights(tmp_path)
    (base / 'vae/model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    assert check_weights(tmp_path)


def test_bad_config_is_reported(tmp_path):
    _, avatar = complete_weights(tmp_path)
    (avatar / 'base_model/config.json').write_text('{invalid')
    assert any('config.json' in e for e in check_weights(tmp_path))


def test_missing_weights_cli_has_actionable_download_command(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'preflight.py'
    result = subprocess.run([sys.executable, '-X', 'utf8', str(script), '--project', str(tmp_path), '--weights-only'],
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 2
    assert 'python api_service/download_models.py' in result.stdout
    assert 'huggingface.co/meituan-longcat/' in result.stdout
    assert 'Traceback' not in result.stderr


def test_download_failure_does_not_echo_credentials(monkeypatch, capsys):
    import types
    import download_models
    def failed(**kwargs):
        raise RuntimeError('https://user:SECRET@example.invalid?token=SECRET')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=failed))
    monkeypatch.setattr(sys, 'argv', ['download_models.py'])
    assert download_models.main() == 2
    assert 'SECRET' not in capsys.readouterr().out
