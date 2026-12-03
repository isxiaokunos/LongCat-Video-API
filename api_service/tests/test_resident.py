"""CPU-only regression tests for persistent engine adaptation and task processing."""
import importlib.util
import json
import sqlite3
import sys
import uuid
from argparse import Namespace
from pathlib import Path


def test_upstream_ast_split_reuses_model(tmp_path):
    source = tmp_path / 'official_demo.py'
    source.write_text('''\
import os
load_calls = 0
class P:
    def __init__(self):
        self.calls = 0
    def to(self, n):
        return self
    def generate_ai2v(self, **kwargs):
        self.calls += 1
        return self.calls

def generate(args):
    checkpoint_dir = args.checkpoint_dir
    input_json = args.input_json
    output_dir = args.output_dir
    prompt = input_json
    rank = 0
    num_gpus = 1
    local_rank = 0
    global_rank = 0
    num_processes = 1
    cp_rank = 0
    cp_size = 1
    cp_split_hw = (1,1)
    tokenizer = 1
    text_encoder = 2
    vae = 3
    scheduler = 4
    global load_calls
    load_calls += 1
    dit = 5
    audio_encoder = 6
    audio_feature_extractor = 7
    vocal_separator = 8
    pipe = P().to(local_rank)
    os.makedirs(output_dir, exist_ok=True)
    global_seed = 42
    output = pipe.generate_ai2v(prompt=prompt)
    with open(os.path.join(output_dir, 'result.txt'), 'w') as f:
        f.write(str(output))
''')
    spec = importlib.util.spec_from_file_location('fake_official', source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from avatar_api.resident_engine import _compile_phase
    init = _compile_phase(mod, phase='bootstrap')
    run = _compile_phase(mod, phase='infer')
    state = init(Namespace(checkpoint_dir='x', input_json='warm', output_dir=str(tmp_path/'warm')))
    assert state['pipe'].calls == 0
    for i in (1, 2):
        out = tmp_path / f'job{i}'
        run(Namespace(checkpoint_dir='x', input_json=f'job{i}', output_dir=str(out)), state)
        assert (out / 'result.txt').read_text() == str(i)
    assert init.__globals__["load_calls"] == 1
    assert state['pipe'].calls == 2


def test_resident_job_processing_and_per_step_logging(monkeypatch, tmp_path):
    from avatar_api import app as api
    from avatar_api import resident_worker as rw
    project = tmp_path / 'repo'
    project.mkdir()
    data_dir = project / 'api_data'
    data_dir.mkdir()
    monkeypatch.setattr(api, 'CFG', api.Settings(project=project, data_dir=data_dir, execution_mode='resident'))
    monkeypatch.setattr(api, 'DB_PATH', data_dir / 'jobs.sqlite3')
    api.init_db()

    class FakeLoadedModel:
        def __init__(self):
            self.load_count = 0
            self.calls = 0
        def load(self):
            self.load_count += 1
        def infer(self, jd, mode, opts):
            self.calls += 1
            print(f"Generating segment 1/{opts['num_segments']}...")
            for n in range(9):
                sys.stderr.write(f'\rDenoising: {int(n*100/8):3d}%|##########| {n}/8 [00:00<00:00, 17.72s/it]')
            sys.stderr.write('\n')
            (jd / 'outputs' / 'ai2v_demo_1.mp4').write_bytes(b'mp4 placeholder')

    engine = FakeLoadedModel()
    engine.load()
    rids = []
    for _ in range(2):
        jid = str(uuid.uuid4())
        rids.append(jid)
        jd = api.job_dir(jid)
        (jd/'outputs').mkdir(parents=True)
        with api.db() as con:
            con.execute('INSERT INTO jobs (id,mode,status,created_at,num_segments,params_json) VALUES(?,?,?,?,?,?)',
                        (jid,'ai2v','queued',api.now(),1,json.dumps({'num_segments':1})))
    for jid in rids:
        row = rw.pop_job()
        assert row['id'] == jid
        assert rw.run_job(engine, row) is False
        assert api.get_row(jid)['status'] == 'succeeded'
        assert api.get_row(jid)['denoising_step'] == 8
        assert '[segment 1/1] Denoising:' in (api.job_dir(jid)/'run.log').read_text()
    assert engine.load_count == 1
    assert engine.calls == 2


def test_resident_cancelled_job_does_not_mark_success(monkeypatch, tmp_path):
    from avatar_api import app as api
    from avatar_api import resident_worker as rw
    project = tmp_path / 'p'
    project.mkdir()
    data_dir = project / 'api_data'
    data_dir.mkdir()
    monkeypatch.setattr(api, 'CFG', api.Settings(project=project, data_dir=data_dir, execution_mode='resident'))
    monkeypatch.setattr(api, 'DB_PATH', data_dir / 'jobs.sqlite3')
    api.init_db()
    jid = str(uuid.uuid4())
    (api.job_dir(jid) / 'outputs').mkdir(parents=True)
    with api.db() as con:
        con.execute('INSERT INTO jobs(id,mode,status,created_at,num_segments,params_json) VALUES (?,?,?,?,?,?)',
                    (jid,'ai2v','queued',api.now(),1,json.dumps({'num_segments':1})))
    row = rw.pop_job()
    class FakeEngine:
        def infer(self, jd, mode, opts):
            with api.db() as con:
                con.execute("UPDATE jobs SET status='cancelling' WHERE id=?", (jid,))
            raise rw.Cancelled('job cancelled')
    assert rw.run_job(FakeEngine(), row) is True  # Cancellation recycles CUDA worker for safety
    assert api.get_row(jid)['status'] == 'cancelled'
    assert api.get_row(jid)['return_code'] == 130
