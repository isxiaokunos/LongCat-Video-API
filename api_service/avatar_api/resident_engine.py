"""Adapt the locally installed official LongCat demo generators into a resident model.

This file does not duplicate or replace upstream inference math. It splits each
upstream generate(args) at guarded AST landmarks. If upstream layout changes,
preflight fails rather than silently running a different algorithm.

Only one process and one GPU. Single and multi-person paths reuse the same
Avatar 1.6 BF16/INT8/FP8 pipeline loaded from the single-person initializer.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import os
import socket
import textwrap
from argparse import Namespace
from pathlib import Path


class UnsupportedSource(RuntimeError):
    pass


def _target_name(node: ast.stmt) -> str | None:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            return targets[0].id
    return None


def _compile_phase(module, *, phase: str):
    """Compile upstream statements, retaining their *own* globals/imports."""
    src = textwrap.dedent(inspect.getsource(module.generate))
    fn = ast.parse(src).body[0]
    if not isinstance(fn, ast.FunctionDef):
        raise UnsupportedSource('Expected official generate(args) function')
    body = fn.body
    rank_at = next((i for i, n in enumerate(body) if _target_name(n) == 'rank'), -1)
    seed_at = next((i for i, n in enumerate(body) if _target_name(n) == 'global_seed'), -1)
    if not (0 < rank_at < seed_at < len(body) - 2):
        raise UnsupportedSource('Official generate() startup / inference landmarks changed')
    setup = body[:rank_at]
    init = body[rank_at:seed_at]
    runtime = body[seed_at:]
    # Guard that we are not accidentally running complete generate() per request.
    init_names = {n.id for node in init for n in ast.walk(node)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    required = {'local_rank', 'cp_rank', 'pipe', 'vocal_separator', 'dit'}
    if not required.issubset(init_names):
        raise UnsupportedSource(f'Official model init changed: missing {required - init_names}')
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'generate_ai2v'
               for node in runtime for n in ast.walk(node)):
        raise UnsupportedSource('Official generate_ai2v call not found in inference phase')

    if phase == 'bootstrap':
        selected = copy.deepcopy(setup + init)
        selected.append(ast.Return(value=ast.Call(func=ast.Name(id='locals', ctx=ast.Load()), args=[], keywords=[])))
        name = '_lc_bootstrap'
        argspec = ast.arguments(posonlyargs=[], args=[ast.arg(arg='args')], vararg=None,
                                 kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    elif phase == 'infer':
        selected = copy.deepcopy(setup)
        # Existing 'setup' assignments (such as prompt/input paths) stay per-job.
        # Only model/distributed variables from bootstrap are restored.
        names = ['rank', 'num_gpus', 'local_rank', 'global_rank', 'num_processes',
                 'cp_rank', 'cp_size', 'cp_split_hw', 'tokenizer', 'text_encoder',
                 'vae', 'scheduler', 'dit', 'audio_encoder', 'audio_feature_extractor',
                 'vocal_separator', 'pipe']
        if not set(names).issubset(init_names):
            raise UnsupportedSource(f'Official init missing shared variables: {set(names) - init_names}')
        for name_i in names:
            selected.append(ast.Assign(targets=[ast.Name(id=name_i, ctx=ast.Store())],
                                       value=ast.Subscript(value=ast.Name(id='state', ctx=ast.Load()),
                                                           slice=ast.Constant(value=name_i),ctx=ast.Load())))
        # The model-load phase created the output folder in one upstream variant;
        # each job needs its own new output directory.
        selected.append(ast.Expr(value=ast.Call(
            func=ast.Attribute(value=ast.Name(id='os', ctx=ast.Load()), attr='makedirs', ctx=ast.Load()),
            args=[ast.Name(id='output_dir', ctx=ast.Load())],
            keywords=[ast.keyword(arg='exist_ok', value=ast.Constant(True))])))
        selected.extend(copy.deepcopy(runtime))
        name = '_lc_infer'
        argspec = ast.arguments(posonlyargs=[], args=[ast.arg(arg='args'), ast.arg(arg='state')], vararg=None,
                                 kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    else:
        raise ValueError(phase)
    new_fn = ast.FunctionDef(name=name, args=argspec, body=selected, decorator_list=[])
    prog = ast.fix_missing_locations(ast.Module(body=[new_fn], type_ignores=[]))
    env = dict(module.__dict__)
    exec(compile(prog, inspect.getfile(module) + f':{phase}', 'exec'), env)
    return env[name]


def _import_demo(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise UnsupportedSource(f'Cannot import official script {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _env_for_distributed() -> None:
    # Official code insists on torch.distributed even on a single GPU.
    os.environ['RANK'] = '0'
    os.environ['LOCAL_RANK'] = '0'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        os.environ['MASTER_PORT'] = str(sock.getsockname()[1])


def args_from_options(project: Path, jd: Path, mode: str, options: dict) -> Namespace:
    values = dict(options)
    values.update(
        input_json=str(jd / 'input.json'), output_dir=str(jd / 'outputs'),
        checkpoint_dir=str(project / 'weights' / 'LongCat-Video-Avatar-1.6'),
        context_parallel_size=1, stage_1='ai2v' if mode == 'multi_ai2v' else mode,
        model_type='avatar-v1.6',
    )
    return Namespace(**values)


class ResidentEngine:
    def __init__(self, project: Path, data_dir: Path, profile: dict):
        self.project = project
        self.data_dir = data_dir
        self.profile = profile
        self.state = None
        self.single_infer = None
        self.multi_infer = None

    def load(self):
        _env_for_distributed()
        import torch
        single = _import_demo(self.project / 'run_demo_avatar_single_audio_to_video.py', '_longcat_official_single')
        multi = _import_demo(self.project / 'run_demo_avatar_multi_audio_to_video.py', '_longcat_official_multi')
        bootstrap = _compile_phase(single, phase='bootstrap')
        self.single_infer = _compile_phase(single, phase='infer')
        self.multi_infer = _compile_phase(multi, phase='infer')
        warm = self.data_dir / 'resident_bootstrap_input.json'
        warm.write_text(json.dumps({'prompt': 'bootstrap', 'cond_audio': {'person1': str(warm)}}, ensure_ascii=False))
        fake_job = self.data_dir / 'resident_bootstrap_job'
        (fake_job / 'outputs').mkdir(parents=True, exist_ok=True)
        (fake_job / 'input.json').write_bytes(warm.read_bytes())
        opts = {
            'resolution': '480p', 'num_segments': 1, 'num_inference_steps': 50,
            'ref_img_index': 10, 'mask_frame_range': 0, 'text_guidance_scale': 4.0,
            'audio_guidance_scale': 4.0, 'lora_path': 'loraB/lora.safetensors',
            'lora_multiplier': 0.8, 'mix_steps': 4, 'mix_alpha': 1.0,
            'save_every_segment': False,
            'use_distill': self.profile['use_distill'],
            'use_int8': self.profile['use_int8'], 'use_fp8': self.profile['use_fp8'],
            'compile_dit': self.profile['compile_dit'],
            'compile_vae': self.profile['compile_vae'],
        }
        args = args_from_options(self.project, fake_job, 'ai2v', opts)
        print('[RESIDENT] Startup profile: ' + json.dumps(self.profile, sort_keys=True), flush=True)
        print('[RESIDENT] Loading LongCat model and audio models once...', flush=True)
        self.state = bootstrap(args)
        print('[RESIDENT] Model loaded. GPU allocated memory: %.2f GiB' %
              (torch.cuda.memory_allocated(0) / 1024**3), flush=True)
        # Dispose bootstrap only; these are not model weights.
        try:
            warm.unlink()
        except OSError:
            pass

    def infer(self, jd: Path, mode: str, options: dict):
        if self.state is None:
            raise RuntimeError('Model is not loaded')
        args = args_from_options(self.project, jd, mode, options)
        if self.profile['use_distill'] and options['mix_steps'] > 0:
            self.state['dit'].enable_lora_mix('dmd', 'opsd', options['mix_alpha'], options['mix_steps'])
        try:
            with __import__('torch').inference_mode():
                (self.multi_infer if mode == 'multi_ai2v' else self.single_infer)(args, self.state)
        finally:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()

    def close(self):
        self.state = None
        import gc
        import torch
        gc.collect()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
