import concurrent.futures as futures
import copy
import inspect
import math
from pathlib import Path
import shutil
import textwrap
import threading
import time

import attempt
import memory
import workflow as original
from frozen_integrated import index_visible
from frozen_protocol import stages, install_ast_lock
from three_d_rsi.metrics import aggregate
from three_d_rsi.rsi.access import visible_bundle
from three_d_rsi.rsi.campaign import frozen, PauseRequested
from three_d_rsi.rsi.registry import Registry, seed_bundle
from three_d_rsi.rsi.runtime import materialize_context, score_submission
from three_d_rsi.rsi.store import atomic, digest, read

from .adapter import TEST_LIBRARY, full_context
from .paths import PARTITION, REVISION, SOURCE
import boot
from guided_parallel import Resources


def make_test_attempt():
    source = textwrap.dedent(inspect.getsource(attempt.Attempt.episode))
    begin = source.index("    payload=dict(stage='retrieve'")
    end = source.index('    previous=None', begin)
    source = source[:begin] + '''    selected=context(bundle,[])
    selected['domains']={key:node for key,node in selected['domains'].items() if key in bundle['skills']}
    selected.update(catalog=memory.catalog(bundle),graph=bundle['edges'],library_root='/input/library')
    selection=dict(guidance='Select relevant enabled memory within the same 8-request Actor budget and return complete code.')
    frozen(folder/'retrieval.json',dict(bundle=bundle_id,mode='actor-integrated',
        separate_retrieval_calls=0,actor_normal_limit=8,actor_error_retries=2,
        visible_nodes=len(bundle['skills'])+len(bundle['tools']),learning_enabled=False))
''' + source[end:]
    old = 'bundle=self.registry.get(bundle_id);self.library.index_skills(bundle)'
    if source.count(old) != 1:
        raise ValueError('Pinned Attempt structure changed')
    source = source.replace(old, 'bundle=TEST_LIBRARY.get();index_visible(self.library,bundle)')
    source = source.replace('materialize_context(inp,selected)', 'materialize_context(inp,full_context(bundle))')
    namespace = dict(attempt.__dict__, TEST_LIBRARY=TEST_LIBRARY, memory=memory,
                     index_visible=index_visible, full_context=full_context)
    exec(compile(source, __file__ + ':test_episode', 'exec'), namespace)
    episode = namespace['episode']

    class TestAttempt(attempt.Attempt):
        def episode(self, task, index, bundle_id, evaluator):
            if task['split'] != 'test':
                raise ValueError('Integrated Actor is test-only')
            bundle, _ = visible_bundle(self.registry.get(bundle_id), self.config['skill_access'])
            token = TEST_LIBRARY.set(bundle)
            try:
                return episode(self, task, index, bundle_id, evaluator)
            finally:
                TEST_LIBRARY.reset(token)
    return TestAttempt


def computed_record(path):
    if not path.exists():
        return False
    row = read(path)
    score = path.parent / 'evaluation/scores.json'
    if not score.exists():
        return False
    scores = read(score)
    required = ['surface_f1', 'normalized_chamfer', 'detail_score', 'scale_error', 'uni3d', 'dinov2']
    metrics = scores.get('metrics', {})
    return (row.get('execution_status') == 'complete' and row.get('score_status') == 'computed'
            and scores.get('protocol') == 'numeric-six-1.2'
            and all(type(metrics.get(key)) in (int, float) and math.isfinite(metrics[key]) for key in required))


class Workflow(original.Workflow):
    def __init__(self, *args, **kwargs):
        original.Resources = Resources
        install_ast_lock()
        self.test_attempt = make_test_attempt()
        super().__init__(*args, **kwargs)

    def checkpoint(self):
        super().checkpoint()
        if shutil.disk_usage(self.root).free < 10 * 1024**3:
            atomic(self.root / 'capacity_checkpoint.json', dict(reason='disk_free_below_10_GiB', cleanup=False, unix=time.time()))
            self.request_stop()
            raise PauseRequested('Low disk checkpoint; all evidence retained')

    def wave(self, requests, bundle_id, split='train'):
        super().wave(requests, bundle_id, split)
        if split == 'train' and requests and all(number == 1 and index < 5 for index, number, _ in requests):
            valid = [index for index, _, _ in requests if computed_record(
                self.attempt_root(index, 1) / 'episode_0000/round_001/round.json')]
            frozen(self.root / 'first_wave_validation.json', dict(status='passed' if valid else 'failed',
                computed_initial_tasks=valid, tasks=len(requests), protocol='numeric-six-1.2'))
            if not valid:
                raise RuntimeError('First training wave has no verified computed result; admission blocked')

    def review(self, batch, phase, first, end, targets):
        answer = super().review(batch, phase, first, end, None)
        if first == 0 and phase == 0:
            gate = self.root / 'real_training_pilot.json'
            passed = answer is not None and read(self.root / 'first_wave_validation.json')['status'] == 'passed'
            frozen(gate, dict(status='passed' if passed else 'failed', batch=1,
                first_wave_scored=True, evolver_decision_valid=answer is not None,
                includes_original_attempts=True, real_paid_calls=True))
            if not passed:
                raise RuntimeError('First real Evolver review failed; remaining training blocked')
        return answer

    def progress(self, status='training'):
        super().progress(status)
        with self.progress_lock:
            value = read(self.root / 'progress.json')
            value.update(evaluation_expected=1668,
                evaluation_complete=len(list((self.root / 'evaluations').glob('*/*/*/runs/*/summary.json'))))
            atomic(self.root / 'progress.json', value)

    def test(self):
        bundle = read(self.root / 'exports/B_post.json')
        key = digest(bundle)
        imported = self.root / 'imported-agent.json'
        training = self.root / 'training_complete.json'
        admitted = ((training.exists() and read(training)['tasks'] == 100 and read(training)['bundle'] == key)
                    or (imported.exists() and read(imported)['bundle'] == key and read(imported)['training_performed'] is False))
        if not admitted or digest(self.registry.get()) != key:
            raise ValueError('Train100 freeze not complete or immutable')
        plan = stages(self.manifest, read(PARTITION))
        root = self.root / 'evaluations' / REVISION
        frozen(root / 'plan.json', dict(bundle=key, stages=plan, normal_requests=8, error_retries=2,
            separate_retrieval_requests=0, learning_enabled=False, unique_tasks=900, evaluation_runs=1668))
        summaries = {}
        for stage in plan:
            self.checkpoint()
            directory = root / stage['name']
            tasks = stage['tasks']
            registry = Registry(directory / 'registry')
            registry.initialize()
            registry.put(bundle)
            pointer = directory / 'registry/current.json'
            if read(pointer)['bundle'] not in {key, digest(seed_bundle())}:
                raise ValueError('Test library pointer changed')
            atomic(pointer, dict(bundle=key))
            config = copy.deepcopy(self.config)
            config['skill_access'] = stage['skill_access']
            frozen(directory / 'stage.json', dict(config=config, tasks=tasks, bundle=key, learning_enabled=False))
            controller = self.test_attempt(directory, self.adapter, config, resources=self.resources,
                executor=self.executor, scorer=self.scorer)
            frozen(directory / 'owner.json', dict(adapter=controller.adapter_identity,
                config=controller.config, runtime=controller.runtime_identity))

            def solve(index):
                self.checkpoint()
                run_id = f'task-{index:04d}-attempt-1'
                if (directory / 'runs' / run_id / 'summary.json').exists():
                    return
                controller = self.test_attempt(directory, self.adapter, config, resources=self.resources,
                    executor=self.executor, scorer=self.scorer)
                result = controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[tasks[index]]), run_id)
                if result['bundle'] != key:
                    raise ValueError('Test used a different frozen bundle')
                self.progress('evaluating:' + stage['name'])

            if stage is plan[0]:
                gate = self.root / 'real_test_pilot.json'
                if gate.exists() and read(gate)['status'] != 'passed':
                    raise RuntimeError('Failed test pilot remains blocked')
                if not gate.exists():
                    solve(0)
                    passed = computed_record(directory / 'runs/task-0000-attempt-1/episode_0000/round_001/round.json')
                    frozen(gate, dict(status='passed' if passed else 'failed', stage=stage['name'],
                        task_id=tasks[0]['task_id'], normal_requests=8, error_retries=2, counted_in_1668=True))
                    if not passed:
                        raise RuntimeError('Test pilot requires original execution and six computed metrics')
            errors = []
            with futures.ThreadPoolExecutor(max_workers=boot.POLICY['test_task_workers'], thread_name_prefix='codex-test') as pool:
                jobs = [pool.submit(solve, index) for index in range(len(tasks))]
                for job in futures.as_completed(jobs):
                    if job.cancelled():
                        continue
                    try:
                        job.result()
                    except Exception as exc:
                        errors.append(exc)
                        for pending in jobs:
                            pending.cancel()
            if errors:
                raise errors[0]
            if digest(self.registry.get()) != key or digest(registry.get()) != key:
                raise ValueError('Read-only test modified the Library')
            if list((directory / 'library/experiences').glob('*.json')):
                raise ValueError('Test wrote training experience')
            scores = []
            for index in range(len(tasks)):
                episode = directory / 'runs' / f'task-{index:04d}-attempt-1' / 'episode_0000'
                record = episode / 'round_001/round.json'
                scores.append(read(record)['scores'] if record.exists() else
                              dict(status=read(episode / 'episode.json').get('status', 'api_skipped'), metrics={}))
            summary = dict(tasks=len(tasks), bundle=key, scores=aggregate(scores),
                           skill_access=stage['skill_access'], learning_enabled=False)
            frozen(directory / 'summary.json', summary)
            summaries[stage['name']] = summary
        frozen(self.root / 'test_summary.json', dict(stages=summaries, bundle=key, evaluation_runs=1668,
                                                    unique_test_tasks=900, learning_enabled=False))
