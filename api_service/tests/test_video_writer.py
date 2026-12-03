"""Exercise real FFmpeg success/failure without loading PyTorch or model weights."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import wave

import numpy as np
import pytest


@pytest.fixture
def writer():
    path = Path(__file__).resolve().parents[2] / 'longcat_video' / 'video_writer.py'
    spec = importlib.util.spec_from_file_location('cpu_video_writer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / 'audio.wav'
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\0\0' * 16000)
    return path


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs FFmpeg')
def test_real_mp4_contains_video_and_audio(writer, tmp_path, audio):
    output = tmp_path / 'clip.mp4'
    # Odd image dimensions are padded to meet yuv420p requirements.
    writer.encode_rgb_video(np.zeros((25, 47, 63, 3), dtype=np.uint8), output, audio)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(output)],
                            capture_output=True, check=True)
    streams = json.loads(result.stdout)['streams']
    video = next(s for s in streams if s['codec_type'] == 'video')
    assert video['width'] == 64 and video['height'] == 48
    assert video['pix_fmt'] == 'yuv420p'
    assert any(s['codec_type'] == 'audio' for s in streams)
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='needs FFmpeg')
def test_real_missing_audio_preserves_error_and_existing_output(writer, tmp_path):
    output = tmp_path / 'clip.mp4'
    output.write_bytes(b'previous valid output')
    # Enough input data to hit a closed stdin pipe when FFmpeg rejects audio.
    with pytest.raises(RuntimeError, match='FFmpeg failed') as error:
        writer.encode_rgb_video(np.zeros((64, 240, 320, 3), dtype=np.uint8),
                                output, tmp_path / 'missing-audio.wav')
    assert 'missing-audio.wav' in str(error.value)
    assert 'missing-audio.wav' in output.with_suffix('.ffmpeg.log').read_text()
    assert output.read_bytes() == b'previous valid output'
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs FFmpeg')
def test_shorter_audio_can_close_stdin_after_successful_encode(writer, tmp_path, audio, capsys):
    output = tmp_path / 'short-audio.mp4'
    # One second of audio with eight seconds of frames: -shortest may finish
    # successfully before Python has finished writing the raw frame stream.
    writer.encode_rgb_video(np.zeros((200, 240, 320, 3), dtype=np.uint8), output, audio)
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                             '-of', 'json', str(output)], capture_output=True, check=True)
    assert 0.9 <= float(json.loads(result.stdout)['format']['duration']) < 4
    assert not list(tmp_path.glob('*.part'))


def test_sigkill_is_reported_instead_of_broken_pipe(writer, monkeypatch, tmp_path):
    class ClosedPipe:
        def write(self, data):
            raise BrokenPipeError(32, 'Broken pipe')

        def close(self):
            pass

    class KilledProcess:
        stdin = ClosedPipe()

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(writer.subprocess, 'Popen', lambda *a, **kw: KilledProcess())
    # Windows has no SIGKILL enum; simulate the production Linux signal name.
    monkeypatch.setattr(writer.signal, 'Signals', lambda n: SimpleNamespace(name='SIGKILL'))
    with pytest.raises(RuntimeError, match=r'exit=-9.*SIGKILL.*no stderr'):
        writer.encode_rgb_video(np.zeros((1, 2, 2, 3), dtype=np.uint8),
                                tmp_path / 'clip.mp4', 'audio.wav')


def test_encoding_cancellation_reaps_child_and_removes_partial(writer, monkeypatch, tmp_path):
    events = []

    class InterruptedPipe:
        def write(self, data):
            raise KeyboardInterrupt()

        def close(self):
            events.append('close')

    class Child:
        stdin = InterruptedPipe()

        def kill(self):
            events.append('kill')

        def wait(self):
            events.append('wait')
            return -9

    def launch(command, **kwargs):
        Path(command[-1]).write_bytes(b'incomplete')
        return Child()

    monkeypatch.setattr(writer.subprocess, 'Popen', launch)
    with pytest.raises(KeyboardInterrupt):
        writer.encode_rgb_video(np.zeros((1, 2, 2, 3), dtype=np.uint8),
                                tmp_path / 'clip.mp4', 'audio.wav')
    assert events == ['kill', 'wait', 'close']
    assert not (tmp_path / 'clip.mp4').exists()
    assert not list(tmp_path.glob('*.part'))
