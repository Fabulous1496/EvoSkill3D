"""Explicit, credential-free deployment settings, frozen before any inference."""
import hashlib
import json
import os
from pathlib import Path
import sys

DEPLOYMENT = Path(__file__).resolve().parents[1] / 'rsi/batch_deployment'
MODELS = {'api':None, 'codex': 'gpt-6-astra', 'claude': 'claude-opus-5-5',
          'deepseek': 'deepseek-v4.1-flash-1017', 'kimi': 'kimi-k3.1-pro'}
ENVS = {'api':'MODEL', 'codex': 'OPENAI', 'claude': 'ANTHROPIC', 'deepseek': 'DEEPSEEK', 'kimi': 'KIMI'}
PATH_KEYS = {'dataset', 'state', 'runtime_config', 'hf_home', 'python_tools', 'tools_guide',
             'rg', 'blender_reference', 'harness_package', 'node', 'binary', 'companion',
             'library_bundle', 'training_state'}


def load(path, engine=None):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    forbidden = {'api_key', 'token', 'password', 'secret', 'authorization'}
    if forbidden & {k.lower() for k in cfg}:
        raise ValueError('Store credentials in environment variables, never deployment JSON')
    for key in PATH_KEYS & cfg.keys():
        if cfg[key] is not None:
            p = Path(cfg[key]).expanduser()
            cfg[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    engine = engine or cfg.get('engine', 'deepseek')
    if engine not in MODELS:
        raise ValueError('Unsupported Harness engine')
    cfg['engine'] = engine
    cfg.setdefault('model', MODELS[engine])
    if not cfg['model']:
        raise ValueError('Set the exact requested model ID')
    cfg.setdefault('base_url_env', ENVS[engine] + '_BASE_URL')
    cfg.setdefault('api_key_env', ENVS[engine] + '_API_KEY')
    cfg.setdefault('reasoning_effort', 'high')
    cfg.setdefault('task_workers', 5)
    cfg.setdefault('scoring_workers', 1)
    cfg.setdefault('test_task_workers', 12)
    cfg.setdefault('retry_tasks_per_batch', 5 if engine == 'codex' else 2)
    for key in ('task_workers', 'scoring_workers', 'test_task_workers', 'retry_tasks_per_batch'):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= (5 if key == 'retry_tasks_per_batch' else 64):
            raise ValueError('Invalid positive concurrency/budget: ' + key)
    for key in ('dataset', 'state', 'runtime_config'):
        if key not in cfg:
            raise ValueError('Missing deployment path: ' + key)
    return cfg


def activate(cfg):
    from three_d_rsi.rsi.campaign import frozen
    state = Path(cfg['state'])
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    runtime = state / 'deployment-runtime.json'
    frozen(runtime, cfg)
    os.environ.update(BATCH_RSI_RUNTIME=str(runtime), RSI_RUNTIME_CONFIG=cfg['runtime_config'],
        NO_PROXY='*', no_proxy='*', PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if cfg.get('hf_home'):
        os.environ['HF_HOME'] = cfg['hf_home']
    for key in list(os.environ):
        if key.lower() in {'http_proxy', 'https_proxy', 'all_proxy'}:
            os.environ.pop(key)
    sys.path.insert(0, str(DEPLOYMENT))
    # Legacy deployment module names remain confined to this CLI process.
    import boot
    if boot.RUNTIME != cfg:
        raise ValueError('One experiment configuration per process; use a new CLI invocation')
    from three_d_rsi.agent.runtime_config import runtime_config
    runtime_config()
    return state


def credentials(cfg):
    from three_d_rsi.rsi.transport import validate_base_url
    base, key = os.environ.get(cfg['base_url_env']), os.environ.get(cfg['api_key_env'])
    if not base or not key:
        raise ValueError('Set ' + cfg['base_url_env'] + ' and ' + cfg['api_key_env'])
    validate_base_url(base)
    return base.rstrip('/'), key


def source_identity():
    from three_d_rsi.rsi.store import digest
    package = Path(__file__).resolve().parents[1]
    return digest({str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(package.rglob('*')) if p.is_file() and p.suffix in {'.py', '.json'}})
