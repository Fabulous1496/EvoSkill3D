"""Actor-only baselines with separate model and numeric scoring processes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import shutil
import time

from three_d_rsi.common import PROJECT
from three_d_rsi.rsi.boundaries import snapshot_public, verify_public
from three_d_rsi.rsi.campaign import frozen, PauseRequested
from three_d_rsi.rsi.cli import dataset_manifest
from three_d_rsi.rsi.runtime import run_blender, score_submission, settings
from three_d_rsi.rsi.store import atomic, digest, read
from .settings import credentials, source_identity


def adapter(cfg, mode, offline=False):
    if mode == 'direct':
        from .direct import DirectAdapter
        return DirectAdapter(cfg)
    base, key = ('http://127.0.0.1:1/v1', 'offline-not-used') if offline else credentials(cfg)
    engine = cfg['engine']
    if engine == 'deepseek':
        from .deepseek_harness import install
        install()
        from environment import verify
        from native import BatchAdapter
        actual = BatchAdapter(base, key, verify())
    elif engine == 'kimi':
        from .kimi_harness import Adapter
        package = Path(cfg['harness_package']) / 'node_modules/@moonshot-ai/kimi-code'
        if read(package / 'package.json')['version'] != '2.6.1':
            raise ValueError('Install @moonshot-ai/kimi-code@2.6.1')
        runtime = dict(cfg, namespace=str(Path(__file__).resolve().parents[1] / 'rsi/batch_deployment/namespace.py'))
        actual = Adapter(runtime, base, key)
        actual.harness_identity = dict(engine=engine, version='2.6.1',
            package=digest({str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(package.rglob('*')) if p.is_file()}))
    else:
        from three_d_rsi.rsi.official_agent import OfficialAgentAdapter
        actual = OfficialAgentAdapter(engine=engine, binary=cfg['binary'], companion=cfg.get('companion'),
            base_url=base, model=cfg['model'], api_key=key, rsi=False,
            reasoning_effort=cfg['reasoning_effort'], max_tokens=cfg.get('max_output_tokens', 128000),
            max_requests=cfg.get('harness_requests', 64), timeout=cfg.get('session_seconds', 1800))
    class Actor:
        harness_identity = actual.harness_identity
        def call(self, directory, public):
            if engine == 'kimi':
                return actual.call(directory, public)
            payload = dict(instruction=(Path(public) / 'instruction.txt').read_text(), round=1,
                cameras=read(Path(public) / 'cameras.json'), previous=None,
                skill_context=dict(domains={}, selected=[], execution_order=[], skills={}, tools={}, edges=[]),
                harness_limits=dict(execution_seconds=1800, memory_gib=32, geometry_seconds=1800,
                    render_seconds=14400, evaluation_seconds=21600, normal_model_requests=5 if engine=='deepseek' else cfg.get('harness_requests',64)))
            return actual.call('actor', payload, directory, public)
        def request_stop(self):
            actual.stop_requested = True
    return Actor()


def prepare(cfg, mode, limit=None):
    state = Path(cfg['state'])
    manifest = dataset_manifest(cfg['dataset'])
    # Baselines evaluate all original splits identically and never learn.
    tasks = [dict(t, split='test') for t in manifest['tasks']]
    if limit:
        tasks = tasks[:limit]
    frozen(state / 'manifest.json', dict(schema_version='rsi-tasks-0.1', tasks=tasks))
    frozen(state / 'evaluator.json', read(PROJECT / 'configs/evaluator.release-six-v1.2.json'))
    installed = adapter(cfg, mode, offline=True)
    identity = dict(mode=mode, runtime=cfg, source=source_identity(), manifest=digest(tasks),
        evaluator=digest(read(state / 'evaluator.json')), learning_enabled=False,
        harness=installed.harness_identity, limit=limit)
    if mode == 'harness' and not (state / 'preflight.json').exists():
        if cfg['engine'] == 'deepseek':
            from environment import verify
            from .deepseek_probe import probe
            frozen(state / 'native-probe.json', probe(verify(),state))
        elif cfg['engine'] == 'kimi':
            from .kimi_probe import probe
            runtime = dict(cfg,namespace=str(Path(__file__).resolve().parents[1] / 'rsi/batch_deployment/namespace.py'))
            frozen(state / 'native-probe.json', probe(runtime,state))
    frozen(state / 'preflight.json', identity)
    print(json.dumps(dict(status='prepared', tasks=len(tasks), mode=mode, paid_api_calls=0)))


def run(cfg, mode, limit=None, *, actor=None, executor=run_blender, scorer=score_submission):
    from guided_parallel import Resources
    from .reporting import summarize
    state = Path(cfg['state'])
    # Recheck frozen input, source, resources and installed CLI before any inference.
    prepare(cfg, mode, limit)
    actor = actor or adapter(cfg, mode)
    resources = Resources(scorer is score_submission)
    config = settings(dict(cfg.get('scorer', {})))
    stopped = []
    def stop(*_):
        stopped.append(True)
        if hasattr(actor, 'request_stop'):
            actor.request_stop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, stop)
    def solve(task):
        if stopped:
            raise PauseRequested('Safe task checkpoint')
        folder = state / 'tasks' / task['task_id']
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            private = {n:hashlib.sha256((Path(task['gt']) / n).read_bytes()).hexdigest() for n in ('gt.json','gt.npz')}
            frozen(folder / 'private-identity.json', private)
            if (folder / 'result.json').exists():
                return read(folder / 'result.json')
            public = folder / 'public'
            if not (folder / 'public-hashes.json').exists():
                if public.exists():
                    raise RuntimeError('Interrupted public snapshot retained; inspect before resuming')
                hashes = snapshot_public(task['public'], public)
                # Direct protocol retains the complete public instruction; dsh/Kimi
                # use the generic instruction from the original Harness protocol.
                instruction = (Path(task['public']) / 'instruction.txt').read_text()
                if mode == 'harness' and cfg['engine'] in {'deepseek','kimi'}:
                    from .deepseek_harness import PUBLIC_INSTRUCTION
                    instruction = PUBLIC_INSTRUCTION
                (public / 'instruction.txt').write_text(instruction)
                hashes['instruction.txt'] = hashlib.sha256(instruction.encode()).hexdigest()
                frozen(folder / 'public-hashes.json', hashes)
            verify_public(public, read(folder / 'public-hashes.json'))
            code_path = folder / 'submission.py'
            if not code_path.exists():
                atomic(folder / 'status.json', dict(status='generating'))
                from three_d_rsi.rsi.official_agent import AgentAttemptsExhausted
                try:
                    answer = actor.call(folder / 'actor', public)
                except AgentAttemptsExhausted:
                    answer = None
                if answer is None:
                    row = dict(task_id=task['task_id'], status='no_submission', metrics={})
                    frozen(folder / 'result.json', row)
                    return row
                code_path.write_text(answer['code'])
                frozen(folder / 'generation.json', dict(sha256=hashlib.sha256(code_path.read_bytes()).hexdigest()))
            if hashlib.sha256(code_path.read_bytes()).hexdigest() != read(folder / 'generation.json')['sha256']:
                raise ValueError('Saved Actor code changed')
            atomic(folder / 'status.json', dict(status='executing'))
            execution_path = folder / 'execution.json'
            if execution_path.exists():
                execution = read(execution_path)
            else:
                attempts = folder / 'execution-attempts'
                used = len(list(attempts.glob('*/started.json')))
                if used >= cfg.get('infrastructure_attempts', 3):
                    raise RuntimeError('Execution infrastructure attempt limit exhausted; code retained')
                marker = attempts / f'{used+1:03d}'
                marker.mkdir(parents=True)
                atomic(marker / 'started.json', dict(unix=time.time()))
                if (folder / 'execution').exists():
                    shutil.move(str(folder / 'execution'), str(marker / 'interrupted-output'))
                if (folder / 'execution.log').exists():
                    shutil.move(str(folder / 'execution.log'), str(marker / 'interrupted.log'))
                execution = resources.execute(executor, code_path, public, folder / 'execution',
                    timeout=config['actor_timeout_seconds'], memory_gb=config['sandbox_memory_gb'])
                frozen(execution_path, execution)
            if execution['status'] != 'complete':
                row = dict(task_id=task['task_id'], status='code_fail', metrics={}, execution=execution)
            else:
                atomic(folder / 'status.json', dict(status='scoring'))
                attempts = folder / 'score-attempts'
                used = len(list(attempts.glob('*/started.json')))
                if used >= cfg.get('infrastructure_attempts', 3):
                    raise RuntimeError('Numeric scoring attempt limit exhausted; code retained')
                atomic(attempts / f'{used+1:03d}' / 'started.json', dict(unix=time.time()))
                score = resources.score(scorer, task['gt'], folder / 'execution/prediction.blend',
                    folder / 'evaluation', config, state / 'evaluator.json')
                # Retry a failed numeric infrastructure stage only on explicit
                # resume, using the same saved code and unchanged model budget.
                if score['status'] != 'computed':
                    atomic(folder / 'status.json', dict(status='scoring_failed', scoring_only_resume=True))
                    return dict(task_id=task['task_id'], **score)
                row = dict(task_id=task['task_id'], **score)
            frozen(folder / 'result.json', row)
            atomic(folder / 'status.json', dict(status=row['status']))
            return row
    with (state / '.baseline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = read(state / 'manifest.json')['tasks']
        errors = []
        with ThreadPoolExecutor(max_workers=cfg['task_workers']) as pool:
            jobs = [pool.submit(solve, t) for t in tasks]
            for job in as_completed(jobs):
                if job.cancelled(): continue
                try: job.result()
                except BaseException as exc:
                    errors.append(exc); stop()
                    for pending in jobs: pending.cancel()
        report = summarize(state)
        atomic(state / 'summary.json', report)
        if errors:
            raise errors[0]
        print(json.dumps(report, ensure_ascii=False, indent=2))
