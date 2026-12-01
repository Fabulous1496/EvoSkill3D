"""Separate training and frozen evaluation, using the paper's native adapters."""
import fcntl
from pathlib import Path
import signal
import time

from three_d_rsi.rsi.campaign import frozen
from three_d_rsi.rsi.store import atomic, digest, read
from .settings import credentials, source_identity


def environment(cfg):
    if cfg['engine'] == 'deepseek':
        from environment import verify
        return verify()
    from three_d_rsi.rsi.official_agent import binary_identity
    required = ('binary','python_tools','tools_guide','rg','blender_reference')
    if any(not cfg.get(k) or not Path(cfg[k]).exists() for k in required):
        raise ValueError('Codex requires explicit binary, Python tools, guide, rg and Blender manual')
    import hashlib
    checks = {}
    for key in required:
        path = Path(cfg[key])
        checks[key] = digest({str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}) if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(binary=binary_identity(cfg['binary']), files=checks)


def make_adapter(cfg, info, offline=False):
    base, key = ('http://127.0.0.1:1/v1','offline-not-used') if offline else credentials(cfg)
    if cfg['engine'] == 'deepseek':
        from native import BatchAdapter
        return BatchAdapter(base, key, info)
    from .codex.adapter import CodexAdapter
    return CodexAdapter(base,key,cfg,dict(binaries={'gpt':cfg['binary']}),info)


def prepare(cfg, phase):
    import launch
    if cfg['engine'] not in {'codex','deepseek'}:
        raise ValueError('RSI training/evaluation supports Codex and DeepSeek')
    state = Path(cfg['state'])
    info = environment(cfg)
    data = launch.manifest(cfg['dataset'], read(launch.partition_path()))
    frozen(state / 'manifest.json', data)
    bundle = None
    if phase == 'test':
        path = cfg.get('library_bundle')
        if not path:
            raise ValueError('Frozen tests require library_bundle pointing to training exports/B_post.json')
        from three_d_rsi.rsi.registry import validate
        bundle = read(path); validate(bundle)
    identity = dict(source=source_identity(), runtime=cfg, environment=info,
                    manifest=digest(data), phase=phase, bundle=digest(bundle) if bundle else None)
    path = state / (phase + '-preflight.json')
    if path.exists():
        if read(path) != identity:
            raise ValueError('Prepared source, runtime, native tools or frozen Library changed')
        return info,data
    # Use the real installed CLI against a loopback fixture; no paid API key.
    if cfg['engine'] == 'codex':
        from .codex.fixture import native_fixture
        native_fixture(state / 'preflight' / str(time.time_ns()), cfg,
            dict(binaries={'gpt':cfg['binary']}), info)
    elif phase == 'train':
        from probe import native_probe
        native_probe(info)
    else:
        from frozen_cli import configure
        configure()
        from frozen_probe import probe
        probe(info)
    frozen(path,identity)
    print('Prepared '+phase+': native offline fixture passed; zero paid API calls.')
    return info,data


def run(cfg, phase):
    import boot
    state = Path(cfg['state'])
    if not (state / (phase+'-preflight.json')).exists():
        raise ValueError('Run prepare before paid inference')
    # Validate full inputs and source on resume, without repeating native fixtures.
    info,data = prepare(cfg,phase)
    if phase == 'test' and cfg['engine'] == 'deepseek':
        from frozen_cli import configure
        configure()
    if cfg['engine'] == 'codex':
        from .codex.workflow import Workflow
    else:
        from workflow import Workflow
    actor = make_adapter(cfg,info)
    with (state / '.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner = Workflow(state,actor,data)
        if phase == 'test':
            from three_d_rsi.rsi.registry import seed_bundle
            bundle = read(cfg['library_bundle']); key = digest(bundle)
            old = digest(runner.registry.get())
            if old not in {digest(seed_bundle()),key}:
                raise ValueError('Frozen test registry already has a different library')
            runner.registry.put(bundle)
            atomic(runner.registry.root / 'current.json',dict(bundle=key))
            frozen(state / 'exports/B_post.json',bundle)
            frozen(state / 'imported-agent.json',dict(bundle=key,training_performed=False,
                source='explicit user-supplied library_bundle'))
        for sig in (signal.SIGUSR1,signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,runner.request_stop)
        atomic(state / 'outcome.json',dict(status='running',phase=phase))
        try:
            if phase == 'train': runner.train()
            else: runner.test()
            runner.progress('complete')
            atomic(state / 'outcome.json',dict(status='complete',phase=phase))
        except BaseException as exc:
            from three_d_rsi.rsi.campaign import PauseRequested
            atomic(state / 'outcome.json',dict(status='checkpointed' if isinstance(exc,PauseRequested) else 'needs_inspection',
                                             phase=phase,error_type=type(exc).__name__))
            raise
