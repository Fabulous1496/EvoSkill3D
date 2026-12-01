"""Frozen Test-only Acquire/Transfer/Composition using existing tree masks."""
import concurrent.futures as futures
import contextvars
import copy
from pathlib import Path
import threading
import time

REVISION='rsi-test-actor-integrated5-parallel16-score8-local-1'
PILOT_GATE='framework-v9-pilot.json'
ACTIVE_ACCESS=contextvars.ContextVar('evaluation_skill_access',default=None)

def stages(manifest,partition):
    from three_d_rsi.rsi.access import policy
    domains=['S1','S2','S3','S4','S5']
    train_ids={t['task_id'] for t in manifest['train']['tasks']}
    test=manifest['test']['tasks'];rows=partition['partitions']['test']
    labels={r['id']:r['category'].upper() for r in rows}
    assert len(labels)==len(test) and set(labels)=={t['task_id'] for t in test}
    assert not train_ids & set(labels)
    assert set(labels.values())<=set(domains)|{'HARDSET'}
    result=[]
    for mode in ('acquire','transfer'):
        for domain in domains:
            disabled=[d for d in domains if d!=domain] if mode=='acquire' else [domain]
            result.append(dict(name=mode+'/'+domain,skill_access=policy(dict(disabled_trees=disabled)),
                tasks=[copy.deepcopy(t) for t in test if labels[t['task_id']]==domain]))
    result.append(dict(name='composition/all',skill_access=policy(),
        tasks=[copy.deepcopy(t) for t in test if labels[t['task_id']]=='HARDSET']))
    assert all(t['split']=='test' for s in result for t in s['tasks'])
    return result

def view(bundle):
    from three_d_rsi.rsi.access import visible_bundle
    access=ACTIVE_ACCESS.get()
    return visible_bundle(bundle,access)[0] if access is not None else bundle

def install_masking(attempt,native):
    # Filter all four paths: discovery, native exported files, validation, Actor code.
    # Stored Registry bundle and its identity/hash remain complete and immutable.
    original_episode=attempt.Attempt.episode
    def episode(self,task,*args,**kwargs):
        access=self.config['skill_access'] if task['split']=='test' else None
        token=ACTIVE_ACCESS.set(access)
        try:return original_episode(self,task,*args,**kwargs)
        finally:ACTIVE_ACCESS.reset(token)
    attempt.Attempt.episode=episode
    for name in ('preview','neighbors','context'):
        original=getattr(attempt,name)
        def filtered(bundle,*args,_original=original,_name=name,**kwargs):
            masked=view(bundle);result=_original(masked,*args,**kwargs)
            if _name=='context':result['domains']={k:v for k,v in result['domains'].items() if k in masked['skills']}
            return result
        setattr(attempt,name,filtered)
    old_call=native.BatchAdapter.batch_call
    def batch_call(self,payload,directory,bundle,*args,**kwargs):
        if payload.get('stage')=='retrieve':bundle=view(bundle)
        return old_call(self,payload,directory,bundle,*args,**kwargs)
    native.BatchAdapter.batch_call=batch_call

def install_ast_lock():
    """CPython3.11 shared AST recursion accounting must not race across workers."""
    import ast
    if getattr(ast.parse,'rsi_serialized',False):return
    original=ast.parse;lock=threading.RLock()
    def parse(*args,**kwargs):
        with lock:return original(*args,**kwargs)
    parse.rsi_serialized=True
    ast.parse=parse

def install_workflow(workflow,partition):
    from three_d_rsi.rsi.store import read,atomic,digest
    from three_d_rsi.rsi.campaign import frozen
    from three_d_rsi.rsi.registry import Registry,seed_bundle
    from three_d_rsi.metrics import aggregate
    original_progress=getattr(workflow.Workflow,'_frozen_base_progress',workflow.Workflow.progress)
    workflow.Workflow._frozen_base_progress=original_progress
    def progress(self,status='training'):
        original_progress(self,status)
        with self.progress_lock:
            value=read(self.root/'progress.json')
            value.update(evaluation_protocol=REVISION,
                evaluation_complete=sum(1 for _ in (self.root/'evaluations'/REVISION).glob('*/*/runs/*/summary.json')),
                evaluation_expected=sum(len(s['tasks']) for s in stages(self.manifest,partition)))
            atomic(self.root/'progress.json',value)
    workflow.Workflow.progress=progress

    def test(self):
        bundle=read(self.root/'exports/B_post.json');key=digest(bundle)
        if digest(self.registry.get())!=key:raise ValueError('Frozen Train bundle changed')
        plan=stages(self.manifest,partition)
        root=self.root/'evaluations'/REVISION
        frozen(root/'plan.json',dict(revision=REVISION,bundle=key,learning_enabled=False,
            stages=plan,actor_normal_requests_per_attempt=5,separate_retrieval_requests=0,retrieval_mode='within-actor-budget'))
        summaries={}
        for stage in plan:
            self.checkpoint();directory=root/stage['name'];tasks=stage['tasks']
            registry=Registry(directory/'registry');registry.initialize();registry.put(bundle)
            pointer=directory/'registry/current.json'
            if read(pointer)['bundle'] not in {key,digest(seed_bundle())}:raise ValueError('Eval pointer changed')
            atomic(pointer,dict(bundle=key))
            config=copy.deepcopy(self.config);config['skill_access']=stage['skill_access']
            frozen(directory/'stage.json',dict(bundle=key,manifest=tasks,config=config,learning_enabled=False))
            self.evaluation_stage=stage['name']
            self.progress('evaluating:'+stage['name'])
            def solve(index):
                self.checkpoint();run_id=f'task-{index:04d}-attempt-1'
                if (directory/'runs'/run_id/'summary.json').exists():return
                epoch=directory/'runs'/run_id/'local-generation-epoch.json'
                if not epoch.exists():
                    atomic(epoch,dict(epoch='framework-v9',output_requirement='bare executable Python only',
                        parser='original Python / unique code block / literal DSML script / recognized XML boundary; genuine bugs unchanged'))
                controller=workflow.Attempt(directory,self.adapter,config,number=1,resources=self.resources,
                    executor=self.executor,scorer=self.scorer)
                result=controller.run(dict(schema_version='rsi-tasks-0.1',tasks=[tasks[index]]),run_id)
                if result['bundle']!=key:raise ValueError('Eval used a different bundle')
                self.progress('evaluating:'+stage['name'])
            # Publish immutable owner before the eight first workers start.
            controller=workflow.Attempt(directory,self.adapter,config,resources=self.resources,
                executor=self.executor,scorer=self.scorer)
            frozen(directory/'owner.json',dict(adapter=controller.adapter_identity,
                config=controller.config,runtime=controller.runtime_identity))
            # Fixed first actual evaluation is the real Harness/API pilot, counted in1668.
            if stage is plan[0]:
                gate=self.root/'real-harness-pilot.json'
                solve(0)
                record=directory/'runs/task-0000-attempt-1/episode_0000/round_001/round.json'
                valid=record.exists()
                imported=self.root/'imported-first-pilot.json'
                # A completed five-call pilot with no final code remains a failed
                # sample. A recorded environment transition may resume other tasks,
                # never reissue that exhausted sample or replace its original files.
                if not valid and imported.exists():
                    actor=record.parent/'actor'
                    ledger=read(actor/'request_guard.json')
                    receipts=[read(p) for p in actor.glob('**/wire/*/receipt.json')]
                    valid=(ledger.get('normal')==5 and ledger.get('failed')==0 and len(receipts)==5
                        and all(r.get('http_status')==200 and r.get('terminal') and r.get('identity_verified') for r in receipts))
                atomic(gate,dict(status='passed' if valid else 'failed',
                    stage=stage['name'],task_id=tasks[0]['task_id'],
                    policy='Complete native Actor reply required; original code failures retained, no regeneration'))
                if not valid:raise RuntimeError('Real Harness/API pilot failed; full evaluation blocked; inspect retained receipts')
            # A previously failed gate must remain blocked on every resume.
            if stage is plan[0]:
                gate=self.root/PILOT_GATE
                if gate.exists() and read(gate).get('status')!='passed':
                    raise RuntimeError('Tools-enabled pilot failed; full admission remains blocked')
                if not gate.exists():
                    untouched=[i for i in range(len(tasks)) if not (directory/'runs'/f'task-{i:04d}-attempt-1').exists()]
                    if not untouched:raise RuntimeError('No untouched task available for tools-enabled pilot')
                    pilot=untouched[0]
                    solve(pilot)
                    record=directory/'runs'/f'task-{pilot:04d}-attempt-1'/'episode_0000/round_001/round.json'
                    result=read(record) if record.exists() else {}
                    import math
                    scores=result.get('scores',{})
                    metrics=scores.get('metrics',{})
                    required=['surface_f1','normalized_chamfer','detail_score','scale_error','uni3d','dinov2']
                    passed=(result.get('execution_status')=='complete' and result.get('score_status')=='computed'
                        and scores.get('protocol')=='numeric-six-1.2'
                        and all(type(metrics.get(k)) in (int,float) and math.isfinite(metrics[k]) for k in required))
                    atomic(gate,dict(status='passed' if passed else 'failed',stage=stage['name'],task_index=pilot,
                        task_id=tasks[pilot]['task_id'],required='Original Python execution plus six computed metrics',
                        no_regeneration_of_imported_tasks=True,last_turn_tools_enabled=True,per_round_countdown=True))
                    if not passed:raise RuntimeError('Tools-enabled pilot failed; full admission blocked')
            errors=[]
            import boot
            with futures.ThreadPoolExecutor(max_workers=boot.POLICY['test_task_workers']) as pool:
                jobs=[pool.submit(solve,i) for i in range(len(tasks))]
                for job in futures.as_completed(jobs):
                    if job.cancelled():continue
                    try:job.result()
                    except Exception as exc:
                        errors.append(exc)
                        atomic(directory/'last-controller-error.json',dict(error_type=type(exc).__name__,unix=time.time()))
                        for pending in jobs:pending.cancel()
            if errors:raise errors[0]
            if digest(self.registry.get())!=key or digest(registry.get())!=key:
                raise ValueError('Read-only evaluation modified registry')
            if list((directory/'library/experiences').glob('*.json')):
                raise ValueError('Test wrote training experience')
            scores=[]
            for i in range(len(tasks)):
                episode=directory/'runs'/f'task-{i:04d}-attempt-1'/'episode_0000'
                record=episode/'round_001/round.json'
                scores.append(read(record)['scores'] if record.exists() else
                    dict(status=read(episode/'episode.json').get('status','api_skipped'),metrics={}))
            summary=dict(bundle=key,tasks=len(tasks),scores=aggregate(scores),
                skill_access=stage['skill_access'],learning_enabled=False)
            frozen(directory/'summary.json',summary);summaries[stage['name']]=summary
        frozen(root/'summary.json',dict(revision=REVISION,bundle=key,stages=summaries,
            evaluation_runs=sum(len(s['tasks']) for s in plan),unique_test_tasks=len(self.manifest['test']['tasks']),
            learning_enabled=False))
    # Replace the old all-on900 hook only; original Train remains unchanged.
    workflow.Workflow.test=test
