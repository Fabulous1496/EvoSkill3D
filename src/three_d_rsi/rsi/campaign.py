"""Evolver-directed learning with immutable evidence and isolated experiment state."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from .access import check_proposal, visible_bundle
from .registry import Registry, seed_bundle
from .runtime import Controller, settings
from .store import atomic, digest, encoded, identifier, read, write_new
from three_d_rsi.metrics import aggregate, values, NAMES


class PauseRequested(RuntimeError):
    """Safe checkpoint at the next new API request, used by batch requeue."""


def frozen(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen experiment identity changed: ' + path.name)
    else:
        write_new(path, value)


def official_manifest(dataset, partition, learning_protocol='train_then_test'):
    """Bind local Train/dev assignment to the official index, never caller labels."""
    from .cli import dataset_manifest
    dataset = Path(dataset).resolve()
    expected = partition['source_index_sha256']
    for split in ('train', 'test'):
        path = dataset / 'metadata/all' / (split + '.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[split]:
            raise ValueError('Official dataset index changed')
    manifest = dataset_manifest(dataset, splits=('train', 'test'))
    official = {t['task_id']: t for t in manifest['tasks']}
    if partition.get('schema_version') in {'official-agent-train100-1', 'official-agent-train150-1'}:
        if partition['schema_version'] == 'official-agent-train100-1':
            from .train100 import validate
        else:
            from .train150 import validate
        if learning_protocol != 'train_then_test':
            raise ValueError('Official agent subsets require Train-then-Test')
        validate(dataset, partition)
        result = dict(train=dict(schema_version='rsi-tasks-0.1', tasks=[
            dict(official[r['id']], split='train') for r in partition['partitions']['train']]),
            test=dict(schema_version='rsi-tasks-0.1', tasks=[t for t in manifest['tasks'] if t['split']=='test']))
        geometry_splits = {}
        for split, group in result.items():
            for task in group['tasks']:
                sha = hashlib.sha256((Path(task['gt'])/'gt.npz').read_bytes()).hexdigest()
                if sha in geometry_splits and geometry_splits[sha] != split:
                    raise ValueError('Official partition leaks across geometries')
                geometry_splits[sha] = split
        return result, dict(index_hashes=expected, partition=digest(partition),
                            learning_protocol=learning_protocol, subset_schema=partition['schema_version'])
    assigned = {}
    for split in ('train', 'dev'):
        for row in partition['partitions'][split]:
            key = row['id']
            if key in assigned or key not in official or official[key]['split'] != 'train' or row['family'] != official[key]['family']:
                raise ValueError('Invalid official training partition')
            assigned[key] = split
    if set(assigned) != {k for k, t in official.items() if t['split'] == 'train'}:
        raise ValueError('Partition must cover all official training tasks exactly once')
    if learning_protocol not in {'train_then_test', 'paired_dev'}:
        raise ValueError('Unknown learning protocol')
    if learning_protocol == 'train_then_test':
        assigned = {key: 'train' for key in assigned}
    ledger = dict(tasks={}, families={}, geometries={})
    for key, task in official.items():
        split = assigned.get(key, 'test')
        geometry = hashlib.sha256((Path(task['gt'])/'gt.npz').read_bytes()).hexdigest()
        for group, identity in [('tasks', key), ('families', task['family']), ('geometries', geometry)]:
            old = ledger[group].get(identity)
            if old is not None and old != split:
                raise ValueError('Official partition leaks across ' + group)
            ledger[group][identity] = split
    result = {}
    if learning_protocol == 'train_then_test':
        # Preserve the prior learning order on continuation; include every former dev task.
        ordered = partition['partitions']['train'] + partition['partitions']['dev']
        result['train'] = dict(schema_version='rsi-tasks-0.1', tasks=[dict(official[row['id']], split='train') for row in ordered])
        result['test'] = dict(schema_version='rsi-tasks-0.1', tasks=[dict(t, split='test') for t in manifest['tasks'] if t['split']=='test'])
        return result, dict(index_hashes=expected, partition=digest(partition), ledger=ledger, learning_protocol=learning_protocol)
    for split in ('train', 'dev'):
        result[split] = dict(schema_version='rsi-tasks-0.1', tasks=[
            dict(official[row['id']], split=split) for row in partition['partitions'][split]])
    return result, dict(index_hashes=expected, partition=digest(partition), ledger=ledger)


class BudgetAdapter:
    """One durable API budget across all roles, training and validation runs."""
    def __init__(self, adapter, root, limit):
        self.adapter, self.root, self.limit = adapter, root, limit
        self.stop_requested = False

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def call(self, role, payload, directory, public=None):
        if self.stop_requested and not (Path(directory)/'response.json').exists():
            raise PauseRequested('Scheduler checkpoint requested; current stage saved')
        relative = str(Path(directory).relative_to(self.root))
        marker = self.root/'calls'/(digest(relative)+'.json')
        if not marker.exists():
            if len(list((self.root/'calls').glob('*.json'))) >= self.limit:
                raise RuntimeError('Campaign role-call budget exhausted; state retained')
            write_new(marker, dict(role=role, directory=relative))
        return self.adapter.call(role, payload, directory, public)


def comparison(parent, candidate):
    """Actual paired measurements, with missingness/failures alongside valid means."""
    pairs = {}
    for key in NAMES:
        matched = [(values(a)[key], values(b)[key]) for a, b in zip(parent, candidate)
                   if a['status'] == b['status'] == 'computed' and
                   values(a)[key] is not None and values(b)[key] is not None]
        pairs[key] = dict(count=len(matched), mean_delta=sum(b-a for a,b in matched)/len(matched) if matched else None)
    return dict(parent=aggregate(parent), candidate=aggregate(candidate), paired_successful=pairs,
                note='Valid-only means are not success rates; inspect failures and applicability. No composite or numeric promotion gate.')


class Campaign:
    def __init__(self, root, adapter, manifest, authority, config=None, *, controller_kwargs=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.config = settings(dict(config or {}, autonomous_evolver=True))
        self.manifest, self.authority = manifest, authority
        self.adapter = BudgetAdapter(adapter, self.root, self.config['max_role_calls'])
        self.test_adapter = BudgetAdapter(adapter, self.root/'test', self.config['max_test_role_calls'])
        self.kwargs = controller_kwargs or {}
        existing = self.root/'train/registry/current.json'
        if not (self.root/'identity.json').exists() and existing.exists():
            if read(existing)['bundle'] != digest(seed_bundle()) or list((self.root/'train/runs').glob('*/protocol.json')):
                raise ValueError('Cannot import an unowned learning state into a new campaign')
        self.train = Controller(self.root/'train', self.adapter, self.config, **self.kwargs)
        self.registry = self.train.registry
        identity = dict(schema_version='evolver-campaign-1', adapter=self.train.adapter_identity,
                        config=self.config, authority=authority, manifest=manifest,
                        runtime=self.train.runtime_identity, source=self.source_identity())
        frozen(self.root/'identity.json', identity)
        frozen(self.root/'exports/B_pre.json', seed_bundle())
        if self.config['learning_protocol'] == 'train_then_test':
            if set(manifest) != {'train', 'test'} or any(t['split'] != split for split in manifest for t in manifest[split]['tasks']):
                raise ValueError('Train-then-Test requires separate train and test manifests')
            # Official manifests additionally bind actual geometry identities.
            from .boundaries import validate_manifest
            validate_manifest(dict(schema_version='rsi-tasks-0.1', tasks=manifest['train']['tasks']+manifest['test']['tasks']))

    @staticmethod
    def source_identity():
        src = Path(__file__).resolve().parents[1]
        return digest({str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(src.rglob('*')) if p.is_file() and p.suffix in {'.py','.json'}})

    def run(self):
        with (self.root/'.campaign.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index, task in enumerate(self.manifest['train']['tasks']):
                folder = self.root/'steps'/f'{index:04d}'
                if (folder/'complete.json').exists():
                    continue
                start = folder/'start.json'
                if not start.exists():
                    write_new(start, dict(parent=digest(self.registry.get())))
                parent = read(start)['parent']
                # An already published choice is reconciled before new model work.
                result = self.train.run(dict(schema_version='rsi-tasks-0.1', tasks=[task]), f'task-{index:04d}')
                if result['episodes'][0].get('status') != 'api_skipped':
                    try:
                        self.manage(folder, parent, result['episodes'][0]['experience_refs'], index)
                    except Exception as exc:
                        from .official_agent import AgentAttemptsExhausted
                        if not isinstance(exc, AgentAttemptsExhausted):raise
                        write_new(folder/'management_api_skipped.json',dict(status='api_skipped',
                            reason='Official agent management session attempts exhausted; no update or wait fabricated'))
                write_new(folder/'complete.json', dict(bundle=digest(self.registry.get())))
                atomic(self.root/'progress.json', dict(completed=index+1,total=len(self.manifest['train']['tasks']),
                                                      bundle=digest(self.registry.get()), status='running'))
            frozen(self.root/'exports/B_post.json', self.registry.get())
            if self.config['learning_protocol'] == 'train_then_test':
                frozen(self.root/'training_complete.json', dict(completed=len(self.manifest['train']['tasks']),
                    train_manifest=digest(self.manifest['train']), bundle=digest(self.registry.get())))
                atomic(self.root/'progress.json', dict(status='testing', completed=len(self.manifest['train']['tasks']),
                    total=len(self.manifest['train']['tasks']), bundle=digest(self.registry.get())))
                self.evaluate_test()
            result = dict(status='complete', completed=len(self.manifest['train']['tasks']),
                          bundle=digest(self.registry.get()), **self.costs())
            atomic(self.root/'progress.json', result)
            return result

    def request_stop(self, *_):
        self.adapter.stop_requested=True
        self.test_adapter.stop_requested=True

    def costs(self):
        records = [read(p) for p in self.root.rglob('cost.json')]
        known = [r['usage']['total_tokens'] for r in records if isinstance(r.get('usage'), dict)
                 and type(r['usage'].get('total_tokens')) is int]
        count=len(list((self.root/'calls').glob('*.json')))+len(list((self.root/'test/calls').glob('*.json')))
        return dict(role_calls=count,
                    known_tokens=sum(known), unknown_usage_calls=count-len(known),
                    api_seconds=sum(r.get('seconds',0) for r in records))

    def memory(self, refs, query=None):
        library = self.train.library
        if query is not None:
            terms = query.lower().split()
            ranked = []
            for p in library.root.glob('experiences/*.json'):
                value = library.get(p.stem)
                text = (value['lesson']+' '+value['feedback']).lower()
                ranked.append((sum(t in text for t in terms), p.stem))
            refs = [ref for _,ref in sorted(ranked, reverse=True)]
        result = {}
        for ref in refs:
            value = library.get(identifier(ref))
            item = dict(lesson=value['lesson'][:4000], feedback=value['feedback'][:2000],
                        metrics=value['scores']['metrics'], status=value['scores']['status'],
                        code_excerpt=value['code'][:4000], code_truncated=len(value['code'])>4000)
            if len(encoded(dict(result, **{ref:item}))) > self.config['max_context_chars']//2:
                break
            result[ref] = item
        return result

    def manage(self, folder, parent, refs, index):
        from .reliability import validated_call, ResponseFormatError
        bundle = self.registry.get(parent)
        visible, _ = visible_bundle(bundle, self.config['skill_access'])
        memory = self.memory(refs)
        tool_result = None
        inspection_history = []
        step = 0
        while True:
            limit = getattr(self.adapter, 'management_decision_limit', None)
            if limit is not None and step >= limit:
                frozen(folder/'management_budget_exhausted.json',dict(status='management_budget_exhausted',
                    decisions=step,note='Harness resource limit; no model wait/update fabricated. Retain outstanding lessons for later recovery.'))
                return
            decisions = folder/'training-decisions' if self.config['learning_protocol'] == 'train_then_test' else folder
            request = decisions/f'decision-{step:04d}'
            payload = dict(bundle=visible, experiences=memory, tool_result=tool_result,
                           completed_train_tasks=index+1, total_train_tasks=len(self.manifest['train']['tasks']),
                           budget=self.costs(), max_role_calls=self.config['max_role_calls'],
                           available_rollback_versions=self.ancestors(parent))
            if self.config['learning_protocol'] == 'train_then_test':
                payload['learning_protocol'] = 'train_then_test'
            if limit is not None:
                payload['management_decisions_remaining'] = limit-step
                payload['inspection_history'] = inspection_history[-4:]
            # Budget/elapsed counters change on resume; reuse the exact model input.
            if (request/'payload.json').exists():
                payload=read(request/'payload.json')
            else:
                from .harness import limits, fit_management
                payload['harness_limits']=limits(self.config,'manage',getattr(self.adapter,'max_tokens',None))
                payload=fit_management(payload,self.config['max_context_chars'])
                write_new(request/'payload.json',payload)
            memory=payload['experiences']
            def validate_proposal(answer):
                if answer.get('action')=='inspect_bundle':
                    from .harness import inspect_bundle
                    try:inspect_bundle(visible,answer)
                    except (ValueError,KeyError,TypeError) as exc:
                        raise ResponseFormatError('Invalid library inspection: '+str(exc)) from None
                    return
                if answer.get('action') not in {'validate', 'update'}:return
                try:
                    check_proposal(answer['proposal'],bundle,self.config['skill_access'])
                    self.registry.candidate(parent,answer['proposal'],memory)
                except (ValueError,KeyError,TypeError,SyntaxError) as exc:
                    raise ResponseFormatError('Proposal rejected by harness: '+type(exc).__name__+': '+str(exc)[:500]) from None
            answer = validated_call(self.adapter.call,'manage',payload,request,validate=validate_proposal)
            action = answer.get('action')
            if not isinstance(answer.get('reason'), str) or not answer['reason'].strip():
                raise ValueError('Evolver decisions require a reason')
            if action == 'wait':
                return
            if action == 'inspect_bundle':
                from .harness import inspect_bundle
                tool_result=inspect_bundle(visible,answer)
                inspection_history.append(tool_result)
            elif action == 'recall':
                query = answer.get('query')
                if not isinstance(query,str) or len(query)>2000: raise ValueError('Invalid memory query')
                memory = self.memory([], query)
                tool_result = None
            elif action == 'analyze':
                from .analysis_sandbox import analyze
                code = answer.get('analysis_code')
                if not isinstance(code,str) or len(code)>50000: raise ValueError('Invalid analysis code')
                out = request/'analysis'
                if out.exists() and not (out/'receipt.json').exists():
                    out.rename(request/('interrupted-analysis-'+str(time.time_ns())))
                tool_result = (dict(receipt=read(out/'receipt.json'),result=read(out/'result.json') if (out/'result.json').exists() else None)
                               if (out/'receipt.json').exists() else analyze(code, memory, out))
                if len(encoded(tool_result))>8000:
                    tool_result = dict(status='analysis_result_exceeds_context', receipt=tool_result['receipt'])
            elif action in {'validate', 'update', 'rollback'}:
                if action == 'rollback':
                    target = answer.get('bundle')
                    if target not in self.ancestors(parent): raise ValueError('Rollback target not in experiment lineage')
                    restored = copy.deepcopy(self.registry.get(target)); restored['parent'] = parent
                    candidate = self.registry.put(restored)
                else:
                    proposal = answer.get('proposal')
                    check_proposal(proposal, bundle, self.config['skill_access'])
                    candidate = self.registry.candidate(parent, proposal, memory)
                if self.config['learning_protocol'] == 'train_then_test':
                    # Use a fresh training-only decision namespace on legacy migration.
                    # A prior request to validate is not an adoption decision.
                    if action == 'validate':
                        raise ValueError('Train-then-Test requires an explicit update decision')
                    if not memory:
                        raise ValueError('Training update requires training experience evidence')
                    train_ids = {t['task_id'] for t in self.manifest['train']['tasks']}
                    train_refs = set()
                    for path in (self.root/'train/runs').glob('*/episode_*/episode.json'):
                        episode = read(path)
                        if episode['split'] == 'train' and episode['task_id'] in train_ids:
                            train_refs.update(episode['experience_refs'])
                    for ref in memory:
                        experience = self.train.library.get(ref)
                        if experience['split'] != 'train' or ref not in train_refs:
                            raise ValueError('Non-training experience cannot update the library')
                    evidence = dict(kind='training_experiences', parent=parent, candidate=candidate,
                        train_manifest=digest(self.manifest['train']), experience_refs=sorted(memory), train_task_index=index)
                    decision = dict(decision='accept', reason=answer['reason'])
                    frozen(request/'training_update.json', dict(evidence=evidence, decision=decision))
                    if digest(self.registry.get()) != candidate:
                        self.registry.publish(candidate, parent, evidence=evidence, decision=decision)
                    return
                if action == 'update':
                    raise ValueError('Direct training updates require train_then_test')
                evidence = self.validate(parent, candidate, request)
                decision = validated_call(self.adapter.call,'select',dict(evidence=evidence, proposal_reason=answer['reason']),request/'selection')
                if decision.get('decision') not in {'accept','keep','revise'} or not isinstance(decision.get('reason'),str) or not decision['reason'].strip():
                    raise ValueError('Invalid version selection')
                frozen(request/'decision.json', dict(parent=parent,candidate=candidate,evidence=digest(evidence),**decision))
                if decision['decision'] == 'accept':
                    current = digest(self.registry.get())
                    if current != candidate:
                        self.registry.publish(candidate, parent, evidence=evidence, decision=decision)
                    return
                if decision['decision'] == 'keep':
                    return
                tool_result = dict(validation=evidence, selection=decision)
            else:
                raise ValueError('Unknown Evolver action')
            step += 1

    def ancestors(self, parent):
        result = []
        current = self.registry.get(parent)['parent']
        while current:
            result.append(current)
            current = self.registry.get(current)['parent']
        return result

    def dev(self, bundle_id):
        if self.config['learning_protocol'] != 'paired_dev':
            raise ValueError('Development gates are disabled in Train-then-Test')
        root = self.root/'dev'/bundle_id
        registry = Registry(root/'registry')
        registry.initialize()
        registry.put(self.registry.get(bundle_id))
        atomic(root/'registry/current.json', dict(bundle=bundle_id))
        config = dict(self.config, autonomous_evolver=False)
        controller = Controller(root, self.adapter, config, **self.kwargs)
        controller.run(self.manifest['dev'], 'validation', candidate_bundle=bundle_id)
        paths = sorted((root/'runs/validation').glob('episode_*/round_001/round.json'))
        if len(paths) != len(self.manifest['dev']['tasks']): raise ValueError('Incomplete validation evidence')
        return [read(p)['scores'] for p in paths]

    def validate(self, parent, candidate, request):
        a, b = self.dev(parent), self.dev(candidate)
        evidence = dict(parent=parent, candidate=candidate, dev_manifest=digest(self.manifest['dev']),
                        comparison=comparison(a,b), score_hashes=dict(parent=digest(a),candidate=digest(b)))
        frozen(request/'validation.json', evidence)
        return evidence

    def evaluate_test(self):
        """Evaluate the final frozen library only after all training steps exist."""
        if self.config['learning_protocol'] != 'train_then_test':
            raise ValueError('Final Test requires Train-then-Test')
        completed = self.root/'training_complete.json'
        if not completed.exists() or any(not (self.root/'steps'/f'{i:04d}'/'complete.json').exists()
                                        for i in range(len(self.manifest['train']['tasks']))):
            raise ValueError('Complete all Train tasks before Test evaluation')
        bundle = read(self.root/'exports/B_post.json')
        bundle_id = digest(bundle)
        if read(completed)['bundle'] != bundle_id or digest(self.registry.get()) != bundle_id:
            raise ValueError('Final Test bundle changed after training')
        root = self.root/'test'
        registry = Registry(root/'registry'); registry.initialize(); registry.put(bundle)
        atomic(root/'registry/current.json', dict(bundle=bundle_id))
        controller = Controller(root, self.test_adapter, dict(self.config, autonomous_evolver=False), **self.kwargs)
        result = controller.run(self.manifest['test'], 'final')
        if result['bundle'] != bundle_id or list((root/'library/experiences').glob('*.json')):
            raise ValueError('Test evaluation must not learn or change the final bundle')
        scores = []
        for index, _ in enumerate(self.manifest['test']['tasks']):
            episode_root = root/'runs/final'/f'episode_{index:04d}'
            episode = read(episode_root/'episode.json')
            if episode.get('status') == 'api_skipped':
                scores.append(dict(status='api_skipped',metrics={}))
            else:
                scores.append(read(episode_root/'round_001/round.json')['scores'])
        if len(scores) != len(self.manifest['test']['tasks']):
            raise ValueError('Incomplete final Test evaluation')
        frozen(self.root/'test_summary.json', dict(bundle=bundle_id, test_manifest=digest(self.manifest['test']),
            tasks=len(scores), scores=aggregate(scores), score_hash=digest(scores), learning_enabled=False))
        return result


def main():
    import argparse
    from .sdk_adapter import ResponsesAdapter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--base-url',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--reasoning-effort',default='high')
    p.add_argument('--api-proxy')
    p.add_argument('--max-output-tokens',type=int,default=128000)
    args=p.parse_args()
    os.umask(0o077)
    os.environ['RSI_RUNTIME_CONFIG']=str(args.runtime.resolve())
    if args.state.resolve().is_relative_to(args.dataset.resolve()):p.error('State must be outside dataset')
    config = read(args.config)
    manifest, authority=official_manifest(args.dataset, read(args.partition), settings(config)['learning_protocol'])
    adapter=ResponsesAdapter(args.base_url,args.model,args.max_output_tokens,proxy=args.api_proxy,reasoning_effort=args.reasoning_effort)
    result=Campaign(args.state,adapter,manifest,authority,config).run()
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
