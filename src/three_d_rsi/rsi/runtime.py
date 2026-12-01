"""Fixed controller for label-blind RSI. Model outputs are data, never host programs."""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import time

from three_d_rsi.agent.sandbox import run as run_blender
from three_d_rsi.common import PROJECT
from .boundaries import INSTRUCTION, instruction_for, feedback, execution_feedback, snapshot_public, validate_manifest, verify_public
from .registry import DOMAINS, Registry, retrieve
from .access import policy, visible_bundle, check_proposal
from .store import SkillLibrary, atomic, digest, read, write_new, write_bytes_new
from .previews import render_previews,validate_request
from .reliability import validated_call, ResponseRetriesExhausted, ResponseFormatError

from three_d_rsi.resource_budget import ACTOR_SECONDS, GEOMETRY_SECONDS, RENDER_SECONDS, EVALUATOR_SECONDS, MEMORY_GIB, receipt as budget_receipt

DEFAULTS = dict(schema_version='rsi-training-0.1', implementation_status='development',
    training_rounds_per_asset=3, early_stopping_enabled=False,
    consolidation_assets=5, max_candidates_per_window=4,
    actor_timeout_seconds=ACTOR_SECONDS, evaluator_timeout_seconds=EVALUATOR_SECONDS,
    geometry_timeout_seconds=GEOMETRY_SECONDS, render_timeout_seconds=RENDER_SECONDS, sandbox_memory_gb=MEMORY_GIB,
    max_role_calls=100, max_run_seconds=86400, max_context_chars=48000,
    semantics=['uni3d', 'dinov2'], device='cuda', with_curvature=True,
    promotion_enabled=False, skill_access=policy(), autonomous_evolver=False,
    learning_protocol='train_then_test', max_test_role_calls=1600)


def settings(value):
    config = {**DEFAULTS, **value}
    if set(config) != set(DEFAULTS):
        raise ValueError('Unknown controller configuration')
    for key in ['training_rounds_per_asset', 'consolidation_assets', 'max_candidates_per_window',
                'actor_timeout_seconds', 'evaluator_timeout_seconds', 'geometry_timeout_seconds', 'render_timeout_seconds', 'sandbox_memory_gb', 'max_role_calls',
                'max_run_seconds', 'max_context_chars', 'max_test_role_calls']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('Budget must be a positive integer: ' + key)
    if config['early_stopping_enabled'] is not False:
        raise ValueError('Quality early stopping awaits calibrated criteria in v1')
    if config['promotion_enabled'] is not False:
        raise ValueError('Production promotion awaits evaluator calibration; v1 stages candidates only')
    if type(config['autonomous_evolver']) is not bool:
        raise ValueError('autonomous_evolver must be boolean')
    if config['learning_protocol'] not in {'train_then_test', 'paired_dev'}:
        raise ValueError('Unknown learning protocol')
    if config['training_rounds_per_asset'] > 3:
        raise ValueError('At most three attempts including the initial generation')
    if not isinstance(config['with_curvature'], bool):
        raise ValueError('with_curvature must be boolean')
    if config['device'] not in {'cpu', 'cuda'} or not set(config['semantics']) <= {'uni3d', 'dinov2'}:
        raise ValueError('Invalid scorer configuration')
    config['skill_access'] = policy(config['skill_access'])
    return config


def score_submission(gt, prediction, out, config, frozen_evaluator):
    """Resume completed scores or retry interrupted infrastructure stages without model calls."""
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with (out.parent/('.'+out.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _score_submission(gt,prediction,out,config,frozen_evaluator,lock.fileno())


def _score_submission(gt, prediction, out, config, frozen_evaluator, lock_fd):
    """Trusted numeric process; submitted .blend is opened only in extraction namespaces."""
    out = Path(out)
    if (out / 'scores.json').is_file():
        cached=read(out / 'scores.json')
        if not ((out/'retryable.json').exists() and read(out/'retryable.json').get('retryable')) and cached.get('status') not in {'evaluator_error','verifier_error','verifier_timeout'}:
            return cached
    previous=[p for p in [out,out.parent/'scorer.log',out.parent/'scorer_receipt.json'] if p.exists()]
    if previous:
        archive=out.parent/(out.name+'.attempts')/str(time.time_ns())
        archive.mkdir(parents=True)
        for path in previous:shutil.move(str(path),str(archive/path.name))
    command = [sys.executable, '-m', 'three_d_rsi.rsi.scoring', '--gt', str(gt),
               '--pred', str(prediction), '--out', str(out), '--config', str(frozen_evaluator),
               '--device', config['device'],
               '--geometry-timeout', str(config.get('geometry_timeout_seconds', GEOMETRY_SECONDS)),
               '--render-timeout', str(config.get('render_timeout_seconds', RENDER_SECONDS)),
               '--sandbox-memory-gb', str(config.get('sandbox_memory_gb', MEMORY_GIB))]
    if not config['with_curvature']:
        command.append('--skip-curvature')
    if config['semantics']:
        command += ['--semantics', *config['semantics']]
    env = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', HOME='/tmp',
               PYTHONPATH=str(Path(__file__).resolve().parents[2]),
               HF_HOME=os.environ.get('RSI_HF_HOME', str(PROJECT.parent/'.cache/huggingface')),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NO_PROXY='*',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    for name in ['CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'RSI_RUNTIME_CONFIG']:
        if name in os.environ:
            env[name] = os.environ[name]
    start = time.monotonic()
    with (out.parent / 'scorer.log').open('w') as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=log,
                                 close_fds=True, start_new_session=True,pass_fds=(lock_fd,))
        try:
            code = child.wait(timeout=config['evaluator_timeout_seconds'])
            status = 'verifier_error' if code else 'computed'
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            code, status = child.returncode, 'verifier_timeout'
    receipt = dict(returncode=code, seconds=time.monotonic()-start, status=status)
    write_new(out.parent / 'scorer_receipt.json', receipt)
    if code == 0 and (out / 'scores.json').exists():
        return read(out / 'scores.json')
    from three_d_rsi.metrics import public_report
    result=public_report(dict(status='fail'))
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'retryable.json',dict(retryable=True))
    atomic(out/'scores.json',result)
    return result


def materialize_context(public, context):
    folder = Path(public) / 'skills'
    folder.mkdir()
    for key, node in {**context['skills'], **context['tools']}.items():
        if node.get('code'):
            (folder / (key + '.py')).write_text(node['code'])
    write_new(folder / 'context.json', context)


class Controller:
    def __init__(self, root, adapter, config=None, *, executor=run_blender, scorer=score_submission, skip_scoring=False, task_concurrency=1, resume_failed=False):
        self.root = Path(root).resolve()
        self.adapter = adapter
        self.adapter_identity = dict(backend=type(adapter).__name__)
        for key in ['base_url', 'model', 'max_tokens', 'timeout','api_format','reasoning_effort','harness_identity']:
            if hasattr(adapter, key):
                self.adapter_identity[key] = getattr(adapter, key)
        if hasattr(adapter, 'fixture'):
            self.adapter_identity['fixture_hash'] = digest(adapter.fixture)
        self.config = settings(config or {})
        self.skip_scoring = bool(skip_scoring)
        self.resume_failed = bool(resume_failed)
        if type(task_concurrency) is not int or not 1 <= task_concurrency <= 10:
            raise ValueError('task_concurrency must be from 1 to 10')
        self.task_concurrency = task_concurrency
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.registry = Registry(self.root / 'registry')
        self.library = SkillLibrary(self.root / 'library')
        self.executor, self.scorer = executor, scorer
        self.runtime_identity = None
        if executor is run_blender or scorer is score_submission:
            from three_d_rsi.agent.runtime_config import runtime_config
            self.runtime_identity = runtime_config()
        self.registry.initialize()
        self.library.index_skills(self.registry.get())

    def call(self, role, payload, directory, public=None):
        from .harness import limits
        frozen_payload=Path(directory)/'payload.json'
        if frozen_payload.exists():payload=read(frozen_payload)
        elif not (Path(directory)/'started.json').exists() and not (Path(directory)/'response.json').exists():
            payload=dict(payload,harness_limits=limits(self.config,role,getattr(self.adapter,'max_tokens',None)))
            write_new(frozen_payload,payload)
        return validated_call(self._call_once,role,payload,directory,public)

    def _call_once(self, role, payload, directory, public=None):
        if time.time() - self.started > self.config['max_run_seconds']:
            raise RuntimeError('Run wall budget exhausted')
        cached = (directory / 'response.json').exists()
        calls = list((self.run_root / 'calls').glob('*.json'))
        marker = self.run_root / 'calls' / (digest(str(directory.relative_to(self.run_root))) + '.json')
        if not cached and not marker.exists():
            if len(calls) >= self.config['max_role_calls']:
                raise RuntimeError('Role-call budget exhausted')
            write_new(marker, dict(role=role, directory=str(directory.relative_to(self.run_root))))
        result = self.adapter.call(role, payload, directory, public)
        if not isinstance(result, dict):
            raise ResponseFormatError('Role response must be an object')
        return result

    def run(self, manifest, run_id, candidate_bundle=None):
        from .store import identifier
        validate_manifest(manifest)
        for task in manifest['tasks']:
            task_root = Path(task['gt']).resolve().parent
            public = Path(task['public']).resolve()
            if any(self.root.is_relative_to(p) or p.is_relative_to(self.root) for p in [task_root, public]):
                raise ValueError('State must be outside task data')
        self.run_root = self.root / 'runs' / identifier(run_id)
        self.run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # One writer per run; no concurrent API duplication or bundle publication races.
        import fcntl
        with (self.root / '.controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner = dict(adapter=self.adapter_identity, config=self.config, runtime=self.runtime_identity)
            owner_path = self.root / 'owner.json'
            if owner_path.exists():
                previous_owner = read(owner_path)
                if previous_owner != owner:
                    raise ValueError('State owner/model/configuration changed; use a separate state')
            else:
                write_new(owner_path, owner)
            self.register_splits(manifest)
            if candidate_bundle is not None:
                self.registry.get(candidate_bundle)
                if any(t['split'] != 'dev' for t in manifest['tasks']):
                    raise ValueError('Unpublished candidates may run only on development tasks')
            clock = self.run_root / 'active_time.json'
            consumed = read(clock)['seconds'] if clock.exists() else 0.
            self.started = time.time() - consumed
            entered = time.monotonic()
            try:
                return self._run(manifest, candidate_bundle)
            finally:
                atomic(clock, dict(seconds=consumed + time.monotonic() - entered))

    def register_splits(self, manifest):
        """Persist split assignments across runs, not merely within one manifest."""
        path = self.root / 'partition.json'
        ledger = read(path) if path.exists() else dict(tasks={}, families={}, geometries={})
        manifests = [manifest]
        if not path.exists():
            manifests += [read(p)['protocol']['manifest'] for p in (self.root / 'runs').glob('*/protocol.json')]
        for item in manifests:
            for task in item['tasks']:
                geometry = hashlib.sha256((Path(task['gt']) / 'gt.npz').read_bytes()).hexdigest()
                for group, key in [('tasks', task['task_id']), ('families', task['family']), ('geometries', geometry)]:
                    old = ledger[group].get(key)
                    if old is not None and old != task['split']:
                        raise ValueError('Split leakage across runs: ' + group)
                    ledger[group][key] = task['split']
        atomic(path, ledger)

    def _run(self, manifest, candidate_bundle=None):
        from three_d_rsi.numeric_evaluator import default_config
        evaluator_configs=[]
        for task in manifest['tasks']:
            metadata=read(Path(task['gt'])/'gt.json')
            if metadata.get('schema_version') not in {'rsi-gt-1.1'}:
                raise ValueError('RSI requires versioned release GT')
            evaluator_configs.append(default_config(metadata))
        if not evaluator_configs or any(c != evaluator_configs[0] for c in evaluator_configs):
            raise ValueError('One RSI run must use one evaluator protocol')
        expected=evaluator_configs[0]
        frozen_evaluator = self.run_root / 'evaluator.json'
        if not frozen_evaluator.exists():
            write_new(frozen_evaluator, expected)
        elif read(frozen_evaluator) != expected:
            raise ValueError('Evaluator changed since run was frozen')
        from three_d_rsi.metrics import FEEDBACK_SCHEMA
        from .adapters import EVOLVER_REVISION
        protocol = dict(manifest=manifest, config=self.config, adapter=self.adapter_identity,feedback_schema=FEEDBACK_SCHEMA,evolver_revision=EVOLVER_REVISION,
                        candidate_bundle=candidate_bundle, runtime=self.runtime_identity, scoring_enabled=not self.skip_scoring,
                        scoring_splits=[] if self.skip_scoring else ['train', 'test'], task_concurrency=self.task_concurrency)
        path = self.run_root / 'protocol.json'
        if path.exists():
            previous = read(path)
            if previous['protocol'] != protocol:
                old_protocol = previous['protocol']
                old_concurrency = old_protocol.get('task_concurrency', 1)
                old_comparable = dict(old_protocol)
                new_comparable = dict(protocol)
                old_comparable.pop('task_concurrency', None)
                new_comparable.pop('task_concurrency', None)
                if old_comparable != new_comparable or self.task_concurrency < old_concurrency:
                    raise ValueError('Frozen run configuration changed')
                history = self.run_root / 'protocol-revisions'
                history.mkdir(exist_ok=True)
                revision = len(list(history.glob('revision_*.json'))) + 1
                write_new(history / f'revision_{revision:03d}.json', previous)
                atomic(path, dict(protocol=protocol, started_unix=previous['started_unix'],
                                  initial_bundle=previous['initial_bundle']))
        else:
            write_new(path, dict(protocol=protocol, started_unix=self.started,
                                initial_bundle=candidate_bundle or digest(self.registry.get())))
        frozen_bundle = self.registry.get(read(path)['initial_bundle'])
        _, access_receipt = visible_bundle(frozen_bundle, self.config['skill_access'])
        access_path = self.run_root / 'skill_access.json'
        if access_path.exists():
            if read(access_path) != access_receipt:
                raise ValueError('Frozen skill access changed')
        else:
            write_new(access_path, access_receipt)
        summary_path = self.run_root / 'summary.json'
        if summary_path.exists() and not self.resume_failed:
            return read(self.run_root / 'summary.json')
        if summary_path.exists(): summary_path.unlink()
        results, pending = [], []
        # Entire run is frozen; candidate staging cannot affect dev/test or later assets.
        bundle_id = read(path)['initial_bundle']
        indexed = list(enumerate(manifest['tasks']))
        self.library.index_skills(frozen_bundle)
        def run_one(item):
            index, task = item
            episode_dir = self.run_root / f'episode_{index:04d}'
            result_path = episode_dir / 'episode.json'
            attempt_dir = episode_dir
            existing_attempts = sorted((episode_dir / 'attempts').glob('attempt_[0-9][0-9][0-9]'))
            incomplete_attempts = [prior for prior in existing_attempts
                                   if not (prior / 'episode.json').is_file()]
            if incomplete_attempts:
                attempt_dir = incomplete_attempts[-1]
            if self.resume_failed:
                reusable = []
                for prior in existing_attempts:
                    execution = prior / 'round_001' / 'execution.json'
                    blend = prior / 'round_001' / 'output' / 'prediction.blend'
                    if execution.is_file() and blend.is_file() and not blend.is_symlink():
                        try:
                            if read(execution).get('status') == 'complete':
                                reusable.append(prior)
                        except Exception:
                            pass
                if reusable:
                    if result_path.is_file():
                        return read(result_path)
                    latest = reusable[-1] / 'episode.json'
                    if latest.is_file():
                        task_result = read(latest)
                    else:
                        task_result = dict(task_id=task['task_id'], split=task['split'],
                            status='artifact_reused', bundle_hash=bundle_id, rounds=[],
                            experience_refs=[], reused_blender_attempt=str(reusable[-1].relative_to(self.run_root)))
                    write_new(result_path, task_result)
                    return task_result
            if self.resume_failed:
                for lock_path in episode_dir.glob('round_*/.evaluation.lock'):
                    with lock_path.open('a') as lock:
                        while True:
                            try:
                                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                fcntl.flock(lock, fcntl.LOCK_UN)
                                break
                            except BlockingIOError:
                                time.sleep(5)
            if self.resume_failed and result_path.is_file():
                current = read(result_path)
                round_dirs = list(episode_dir.glob('round_*'))
                has_blender = any((r / 'output' / 'prediction.blend').is_file() and not (r / 'output' / 'prediction.blend').is_symlink() for r in round_dirs)
                error = str(current.get('error', '')).lower()
                model_error = any((r / 'actor_format_failure.json').exists() or (r / 'execution.json').exists() for r in round_dirs) or any(term in error for term in ('format', 'invalid', 'incomplete model response', 'empty model response', 'json response', 'syntax_error'))
                score_retry_rounds = []
                if has_blender:
                    for r in round_dirs:
                        blend = r / 'output' / 'prediction.blend'
                        if not blend.is_file() or blend.is_symlink(): continue
                        scores_path = r / 'evaluation' / 'scores.json'
                        if not scores_path.is_file():
                            score_retry_rounds.append(r); continue
                        try:
                            score = read(scores_path)
                            receipt_path = r / 'scorer_receipt.json'
                            receipt = read(receipt_path) if receipt_path.is_file() else {}
                            if score.get('status') == 'fail' or receipt.get('status') in {'verifier_timeout', 'evaluator_timeout', 'evaluator_error', 'verifier_error'}: score_retry_rounds.append(r)
                        except Exception: score_retry_rounds.append(r)
                if model_error and not has_blender:
                    return current
                if has_blender and not score_retry_rounds:
                    return current
                for r in score_retry_rounds:
                    for name in ['scores.json', 'retryable.json', 'receipt.json']:
                        path = r / 'evaluation' / name
                        if path.is_file(): path.unlink()
                    for name in ['scorer_receipt.json', 'round.json']:
                        path = r / name
                        if path.is_file(): path.unlink()
                if not has_blender:
                    if not incomplete_attempts:
                        attempts = episode_dir / 'attempts'
                        attempts.mkdir(exist_ok=True)
                        attempt_dir = attempts / f'attempt_{len(existing_attempts) + 1:03d}'
                        attempt_dir.mkdir()
                    prior_episode = attempt_dir / 'prior-episode.json'
                    if not prior_episode.exists():
                        write_new(prior_episode, current)
                else:
                    result_path.unlink()
            if time.time() - self.started > self.config['max_run_seconds']:
                raise RuntimeError('Run wall budget exhausted')
            try:
                if attempt_dir == episode_dir:
                    task_result = self.episode(task, index, bundle_id, frozen_evaluator)
                else:
                    task_result = self.episode(task, index, bundle_id, frozen_evaluator,
                                               folder=attempt_dir)
                if attempt_dir != episode_dir:
                    atomic(result_path, task_result)
                return task_result
            except Exception as exc:
                from .official_agent import AgentAttemptsExhausted
                from .stage_recovery import ScoringSkipped
                folder = attempt_dir
                if isinstance(exc, ScoringSkipped):
                    task_result = dict(task_id=task['task_id'], split=task['split'], status='infrastructure_skipped',
                        bundle=bundle_id, rounds=[], experience_refs=[], stage='scoring',
                        reason='Scoring-only recovery exhausted; generated code retained; no regeneration')
                    write_new(folder/'episode.json', task_result)
                    write_new(folder/'retry_candidate.json', dict(task_id=task['task_id'], split=task['split'],
                        stage='scoring', needs_scoring_only_recovery=True, original_evidence_retained=True))
                elif isinstance(exc, AgentAttemptsExhausted):
                    task_result = dict(task_id=task['task_id'], split=task['split'], status='api_skipped',
                        bundle=bundle_id, rounds=[], experience_refs=[],
                        reason='Official agent request exhausted its durable session attempt budget; needs later recovery')
                    write_new(folder/'episode.json', task_result)
                    write_new(folder/'retry_candidate.json',dict(task_id=task['task_id'],split=task['split'],
                        reason=task_result['reason'],original_evidence_retained=True))
                else:
                    # Budget/configuration failures and interrupted execution must
                    # propagate. Publishing a completed episode here hides broken
                    # campaigns and prevents resumption of a saved Actor response.
                    raise
                if attempt_dir != episode_dir:
                    atomic(result_path, task_result)
                return task_result
        if self.task_concurrency == 1:
            task_results = [run_one(item) for item in indexed]
        else:
            with ThreadPoolExecutor(max_workers=self.task_concurrency, thread_name_prefix='rsi-test') as pool:
                task_results = list(pool.map(run_one, indexed))
        for index, (task, task_result) in enumerate(zip(manifest['tasks'], task_results)):
            results.append(task_result)
            if task['split'] == 'train':
                pending.extend(task_result['experience_refs'])
            training_seen = sum(t['split'] == 'train' for t in manifest['tasks'][:index+1])
            if not self.config['autonomous_evolver'] and task['split'] == 'train' and training_seen % self.config['consolidation_assets'] == 0:
                self.consolidate(pending, bundle_id, f'window_{training_seen:04d}')
                pending = []
        if pending and not self.config['autonomous_evolver']:
            self.consolidate(pending, bundle_id, 'window_final')
        costs = [read(p) for p in self.run_root.rglob('cost.json')]
        usage = [r.get('usage') for r in costs]
        known_usage = [u for u in usage if isinstance(u, dict) and isinstance(u.get('total_tokens'), int)]
        result = dict(schema_version='rsi-run-0.1', bundle=bundle_id, episodes=results,
                      role_calls=len(list((self.run_root / 'calls').glob('*.json'))),
                      scoring_enabled=not self.skip_scoring,
                      provider_total_tokens=sum(u['total_tokens'] for u in known_usage) if known_usage else None,
                      unknown_usage_calls=len(usage)-len(known_usage),
                      role_seconds=sum(r.get('seconds', 0) for r in costs),
                      execution_seconds=sum(read(p).get('seconds', 0) for p in self.run_root.glob('episode_*/round_*/execution.json')),
                      scoring_seconds=sum(read(p).get('seconds', 0) for p in self.run_root.glob('episode_*/round_*/scorer_receipt.json')),
                      analysis_seconds=sum(read(p).get('seconds', 0) for p in self.run_root.glob('window_*/analysis/receipt.json')),
                      preview_seconds=sum(read(p).get('seconds', 0) for p in self.run_root.glob('episode_*/round_*/inspection/receipt.json')),
                      elapsed_seconds=time.time()-self.started,
                      candidates_published=0, promotion_status='insufficient_evidence_uncalibrated',
                      backend=type(self.adapter).__name__)
        write_new(self.run_root / 'summary.json', result)
        return result

    def episode(self, task, index, bundle_id, frozen_evaluator, *, folder=None):
        folder = Path(folder) if folder is not None else self.run_root / f'episode_{index:04d}'
        folder.mkdir(exist_ok=True)
        result_path = folder / 'episode.json'
        if result_path.exists():
            return read(result_path)
        public = folder / 'public'
        if public.exists() and not (folder/'input_hashes.json').exists():
            public.rename(folder/('incomplete-public-'+str(time.time_ns())))
        if not public.exists():
            hashes = snapshot_public(task['public'], public)
            write_new(folder / 'input_hashes.json', hashes)
        else:
            hashes = read(folder / 'input_hashes.json')
        verify_public(public, hashes)
        gt = Path(task['gt']).resolve()
        gt_hashes = {name: hashlib.sha256((gt / name).read_bytes()).hexdigest()
                     for name in ['gt.json', 'gt.npz']}
        if (folder / 'private_hashes.json').exists():
            if read(folder / 'private_hashes.json') != gt_hashes:
                raise ValueError('Frozen GT changed')
        else:
            write_new(folder / 'private_hashes.json', gt_hashes)
        bundle = self.registry.get(bundle_id)
        self.library.index_skills(bundle)
        view, _ = visible_bundle(bundle, self.config['skill_access'])
        domains = {k: v for k, v in DOMAINS.items() if k in view['skills']}
        instruction_path=folder/'instruction.json'
        if not instruction_path.exists():write_new(instruction_path,dict(instruction=instruction_for(self.config)))
        instruction=read(instruction_path)['instruction']
        plan = self.call('plan', dict(instruction=instruction, domains=domains), folder / 'plan', public)
        queries = plan.get('queries')
        if not isinstance(queries, list) or not 0 < len(queries) <= 8 or any(not isinstance(q, str) or len(q) > 500 for q in queries):
            raise ValueError('Invalid subgoal queries')
        context = retrieve(bundle, queries, max_chars=self.config['max_context_chars'], access=self.config['skill_access'])
        rounds = self.config['training_rounds_per_asset'] if task['split'] == 'train' else 1
        previous, refs, records = None, [], []
        for number in range(1, rounds+1):
            if previous and self.config['autonomous_evolver']:
                choice = previous['feedback']
                if choice.get('continue') is False:
                    break
                if choice.get('queries'):
                    context = retrieve(bundle, choice['queries'], max_chars=self.config['max_context_chars'], access=self.config['skill_access'])
            if time.time() - self.started > self.config['max_run_seconds']:
                raise RuntimeError('Run wall budget exhausted')
            work = folder / f'round_{number:03d}'
            work.mkdir(exist_ok=True)
            if (work / 'round.json').exists():
                record = read(work / 'round.json')
            else:
                verify_public(public, hashes)
                payload = dict(instruction=instruction, round=number, skill_context=context, previous=previous)
                budget_path=work/'resource_budget.json'
                budget=budget_receipt(self.config['actor_timeout_seconds'],self.config['geometry_timeout_seconds'],self.config['render_timeout_seconds'],self.config['evaluator_timeout_seconds'],self.config['sandbox_memory_gb'])
                if budget_path.exists():
                    if read(budget_path)!=budget:raise ValueError('Round resource budget changed')
                else:write_new(budget_path,budget)
                actor_format_failed=False
                try:answer = self.call('actor', payload, work / 'actor', public)
                except ResponseRetriesExhausted as exc:
                    from .official_agent import AgentAttemptsExhausted
                    if isinstance(exc,AgentAttemptsExhausted):raise
                    # Protocol rejection is a recorded failed attempt, never a host stop
                    # or a fabricated model decision. No submitted code is executed.
                    actor_format_failed=True
                    answer=dict(code='',used_skills=[],summary='')
                    atomic(work/'actor_format_failure.json',dict(status='invalid_actor_response',message=str(exc),source='harness'))
                if set(answer) != {'code', 'used_skills', 'summary'} or not isinstance(answer['code'], str) or len(answer['code']) > 200000:
                    raise ValueError('Invalid Actor response')
                if (not isinstance(answer['used_skills'], list) or len(answer['used_skills']) > 64
                        or any(not isinstance(k, str) or k not in {**context['skills'],**context['tools']} for k in answer['used_skills'])
                        or not isinstance(answer['summary'], str) or len(answer['summary']) > 16000):
                    raise ValueError('Invalid Actor skill declaration or summary')
                code = answer['code']
                code_path = work / 'actor.py'
                if not code_path.exists():
                    write_bytes_new(code_path,code.encode())
                elif code_path.read_text() != code:
                    raise ValueError('Actor code changed')
                # Only copied public data and selected immutable skill code enter /input.
                inp = work / 'input'
                if inp.exists() and not (inp/'skills/context.json').exists():
                    inp.rename(work/('incomplete-input-'+str(time.time_ns())))
                if not inp.exists():
                    shutil.copytree(public, inp)
                    materialize_context(inp, context)
                execution_path = work / 'execution.json'
                if execution_path.exists():
                    execution = read(execution_path)
                else:
                    if (work / 'execution_started.json').exists():
                        # Executor supervisor holds this lock until all children have stopped.
                        with (work / '.execution.lock').open('a') as pending_lock:
                            fcntl.flock(pending_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            archive = work / 'interrupted' / str(time.time_ns())
                            archive.mkdir(parents=True)
                            for name in ['output', 'execution.log', 'execution_started.json']:
                                if (work/name).exists(): shutil.move(work/name, archive/name)
                    write_new(work / 'execution_started.json', dict(code_sha256=digest(code)))
                    try:
                        if actor_format_failed:raise SyntaxError('No valid Actor response')
                        ast.parse(code)
                    except SyntaxError:
                        execution = dict(status='invalid_actor_response' if actor_format_failed else 'syntax_error', seconds=0)
                    else:
                        execution = self.executor(code_path, inp, work / 'output',
                            timeout=self.config['actor_timeout_seconds'], memory_gb=self.config['sandbox_memory_gb'])
                    write_new(execution_path, execution)
                if execution['status'] == 'complete':
                    prediction = work / 'output/prediction.blend'
                    if prediction.is_symlink() or not prediction.is_file():
                        raise ValueError('Invalid submitted file')
                    scores = None
                    if not self.skip_scoring:
                        from .stage_recovery import scoring, checkpoint_adapter
                        scores = scoring(self.scorer, gt, prediction, work / 'evaluation', self.config,
                            frozen_evaluator, checkpoint=lambda: checkpoint_adapter(self.adapter))
                        retry = work / 'evaluation' / 'retryable.json'
                        if (retry.exists() and read(retry).get('retryable')) or scores.get('status') in {'evaluator_error','verifier_error','verifier_timeout'}:
                            raise RuntimeError('Retryable scoring infrastructure failure; resume before learning')
                else:
                    scores = None if self.skip_scoring else dict(status='invalid_prediction')
                numeric = None if self.skip_scoring else feedback(scores)
                # Test/dev never call Evolver and never write the training library.
                analysis = None
                if task['split'] == 'train':
                    log_path = work / 'execution.log'
                    execution_log = ''
                    if log_path.is_file():
                        with log_path.open('rb') as stream:
                            stream.seek(max(0, log_path.stat().st_size - 4000))
                            execution_log = stream.read().decode(errors='replace')
                    prior=[]
                    if number>1:
                        previous_record=read(folder/f'round_{number-1:03d}'/'round.json')
                        prior=[dict(round=number-1,code=previous_record['code'][:40000],code_truncated=len(previous_record['code'])>40000,
                            scores=feedback(previous_record['scores']),feedback=previous_record['next_feedback'])]
                    evolver_payload=dict(domains=domains, code=code,prior_attempts=prior,
                        execution=execution_feedback(execution),
                        execution_log=execution_log, scores=numeric, skill_context=context)
                    if self.config['autonomous_evolver']:
                        evolver_payload.update(autonomous=True, attempts_used=number, attempts_remaining=rounds-number)
                    analysis = self.call('evolver',evolver_payload,work/'evolver', public if self.config['autonomous_evolver'] else None)
                    if set(analysis)=={'inspect_views'}:
                        requested=analysis['inspect_views'];validate_request(requested,numeric)
                        if execution['status']!='complete':raise ValueError('No generated model for preview')
                        diagonal=float(read(gt/'gt.json')['geometry']['diagonal_m'])
                        inspection=render_previews(work/'output/prediction.blend',numeric,requested,diagonal,work/'inspection')
                        visible={k:v for k,v in inspection.items() if k!='public'}
                        analysis=self.call('evolver',dict(**evolver_payload,inspection=visible),work/'evolver_after_preview',
                            Path(inspection['public']) if inspection.get('public') else None)
                    required = {'feedback', 'lesson'}
                    allowed = required | ({'continue', 'queries'} if self.config['autonomous_evolver'] else set())
                    if not required <= set(analysis) or set(analysis)-allowed or any(not isinstance(analysis[k], str) or len(analysis[k]) > 16000 for k in required):
                        raise ValueError('Invalid Evolver feedback')
                    if self.config['autonomous_evolver']:
                        if type(analysis.get('continue')) is not bool:
                            raise ValueError('Evolver must decide continue or stop')
                        queries = analysis.get('queries', [])
                        if not isinstance(queries, list) or len(queries)>8 or any(not isinstance(q,str) or len(q)>500 for q in queries):
                            raise ValueError('Invalid Evolver retrieval request')
                experience_ref = None
                if analysis is not None:
                    experience_ref = self.library.append(dict(split='train',
                        episode_ref=digest(dict(run=str(self.run_root), index=index, round=number)),
                        bundle_hash=bundle_id, round=number, code=code, selected_skills=context['selected'],
                        declared_skills=answer['used_skills'], invocation_evidence='not_instrumented',
                        execution_status=execution['status'], scores=numeric, **analysis))
                record = dict(round=number, bundle_hash=bundle_id, execution_status=execution['status'],
                              score_status=numeric['status'] if numeric is not None else 'not_evaluated', experience_ref=experience_ref,
                              next_feedback=analysis, code=code,
                              code_hash=digest(code), scores=numeric)
                write_new(work / 'round.json', record)
            records.append({k: record[k] for k in ['round', 'execution_status', 'score_status', 'bundle_hash']})
            if record['experience_ref']:
                refs.append(record['experience_ref'])
            previous = dict(code=record['code'], feedback=record['next_feedback']) if task['split'] == 'train' else None
        if {name: hashlib.sha256((gt / name).read_bytes()).hexdigest() for name in gt_hashes} != gt_hashes:
            raise ValueError('GT modified during run')
        result = dict(task_id=task['task_id'], split=task['split'], bundle_hash=bundle_id,
                      rounds=records, experience_refs=refs)
        if task['split']=='train':
            result['trajectory_ref']=self.library.append_trajectory(dict(split='train',
                episode_ref=digest(dict(run=str(self.run_root),index=index)),bundle_hash=bundle_id,experience_refs=refs))
        write_new(result_path, result)
        return result

    def consolidate(self, refs, bundle_id, name):
        folder = self.run_root / name
        if (folder / 'receipt.json').exists():
            return read(folder / 'receipt.json')
        # Bounded recent experiences; full immutable records remain on disk.
        experiences = {key: self.library.get(key) for key in refs[-15:]}
        bundle = self.registry.get(bundle_id)
        view, _ = visible_bundle(bundle, self.config['skill_access'])
        payload = dict(domains={k: v for k, v in DOMAINS.items() if k in view['skills']}, experiences=experiences, bundle=view)
        if len(json.dumps(payload, ensure_ascii=False)) > self.config['max_context_chars']:
            folder.mkdir(exist_ok=True)
            receipt = dict(status='context_budget_exceeded', published=False)
        else:
            answer = self.call('consolidate', payload, folder / 'evolver')
            if 'analysis_code' in answer:
                code = answer['analysis_code']
                if not isinstance(code, str) or len(code) > 50000:
                    raise ValueError('Invalid analysis code budget')
                from .analysis_sandbox import analyze
                output = folder / 'analysis'
                if (output / 'receipt.json').exists():
                    analysis = dict(receipt=read(output / 'receipt.json'),
                                    result=read(output / 'result.json') if (output / 'result.json').exists() else None)
                else:
                    analysis = analyze(code, experiences, output)
                # Keep analysis output within the same model context budget.
                available = self.config['max_context_chars'] - len(json.dumps(payload, ensure_ascii=False))
                if len(json.dumps(analysis, ensure_ascii=False)) > available:
                    analysis = dict(status='analysis_context_budget_exceeded')
                answer = self.call('consolidate', dict(**payload, analysis=analysis), folder / 'after_analysis')
                if 'analysis_code' in answer:
                    raise ValueError('Only one analysis request per window')
            proposal = answer.get('proposal')
            if proposal is None:
                receipt = dict(status='no_candidate', published=False)
            else:
                try:
                    check_proposal(proposal, bundle, self.config['skill_access'])
                    candidate = self.registry.candidate(bundle_id, proposal, experiences)
                    self.library.index_skills(self.registry.get(candidate))
                    receipt = dict(status='insufficient_evidence_uncalibrated', candidate=candidate,
                                   parent=bundle_id, published=False, evidence_refs=list(experiences))
                except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                    receipt = dict(status='invalid_candidate', error=str(exc)[:500], published=False)
        write_new(folder / 'receipt.json', receipt)
        return receipt
