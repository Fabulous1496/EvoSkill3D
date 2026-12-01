"""Journaled five-task RSI: initial solves -> review -> selected retry waves."""
import boot
from pathlib import Path
import concurrent.futures as futures
import fcntl
import shutil
import threading
import time
from three_d_rsi.rsi.runtime import settings, run_blender, score_submission
from three_d_rsi.rsi.registry import Registry, seed_bundle
from three_d_rsi.rsi.store import SkillLibrary, read, write_new, atomic, digest
from three_d_rsi.rsi.campaign import frozen, PauseRequested
from three_d_rsi.rsi.official_agent import AgentAttemptsExhausted
from three_d_rsi.rsi.boundaries import validate_manifest
from three_d_rsi.metrics import aggregate
from attempt import Attempt, sheet
from memory import bounded_bundle, preview
from guided_parallel import Resources


class Workflow:
    def __init__(self,root,adapter,manifest,*,executor=run_blender,scorer=score_submission,production=True):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.adapter=adapter;self.manifest=manifest;self.stop=False
        self.executor,self.scorer=executor,scorer
        self.config=settings(dict(training_rounds_per_asset=3,autonomous_evolver=True,
            max_role_calls=6000,max_test_role_calls=2400,max_run_seconds=2592000,
            max_context_chars=boot.POLICY['selected_context_utf8_bytes']))
        validate_manifest(dict(schema_version='rsi-tasks-0.1',tasks=manifest['train']['tasks']+manifest['test']['tasks']))
        self.registry=Registry(self.root/'train/registry');self.registry.initialize()
        self.library=SkillLibrary(self.root/'train/library')
        self.library.index_skills(self.registry.get())
        self.resources=Resources(production)  # BEFORE wrapping scorer; fixes old empty queue.
        self.prepare_controller('train')
        frozen(self.root/'identity.json',dict(protocol=boot.POLICY,manifest=manifest,
            harness=adapter.harness_identity,config=self.config))
        frozen(self.root/'exports/B_pre.json',seed_bundle())
        self.progress_lock=threading.Lock()

    def prepare_controller(self,split):
        # Serial owner/index publication before workers: immutable write-new
        # records must not have five simultaneous first writers.
        controller=Attempt(self.root/split,self.adapter,self.config,resources=self.resources,
            executor=self.executor,scorer=self.scorer)
        frozen(self.root/split/'owner.json',dict(adapter=controller.adapter_identity,
            config=controller.config,runtime=controller.runtime_identity))

    def request_stop(self,*_):
        self.stop=True;self.adapter.stop_requested=True

    def checkpoint(self):
        if self.stop: raise PauseRequested('Safe batch checkpoint')

    def attempt_root(self,index,number,split='train'):
        return self.root/split/'runs'/f'task-{index:04d}-attempt-{number}'

    def used(self,index):
        return sum((self.attempt_root(index,n)/'allocation.json').exists() for n in (1,2,3))

    def record(self,index,number,split='train'):
        path=self.attempt_root(index,number,split)/'episode_0000/round_001/round.json'
        return read(path) if path.exists() else None

    def progress(self,status='training'):
        with self.progress_lock:
            atomic(self.root/'progress.json',dict(status=status,
                train_tasks_complete=len(list((self.root/'steps').glob('*/complete.json'))),
                train_attempts_complete=len(list((self.root/'train/runs').glob('*/episode_0000/round_001/round.json'))),
                batches_complete=len(list((self.root/'batches').glob('*/complete.json'))),
                test_complete=len(list((self.root/'test/runs').glob('*/summary.json'))),
                bundle=digest(self.registry.get()),unix=time.time()))

    def solve(self,index,number,bundle_id,feedback='',split='train'):
        self.checkpoint()
        path=self.attempt_root(index,number,split);path.mkdir(parents=True,exist_ok=True)
        frozen(path/'allocation.json',dict(index=index,number=number,bundle=bundle_id,
            directive=feedback,split=split))
        if split=='train' and number>3: raise ValueError('Three attempt limit')
        previous=self.record(index,number-1,split) if number>1 else None
        controller=Attempt(self.root/split,self.adapter,self.config,number=number,
            previous=previous,directive=feedback,resources=self.resources,
            executor=self.executor,scorer=self.scorer)
        result=controller.run(dict(schema_version='rsi-tasks-0.1',
            tasks=[self.manifest[split]['tasks'][index]]),path.name)
        if result['bundle']!=bundle_id: raise ValueError('Actor bundle changed within wave')
        self.progress('training' if split=='train' else 'testing')
        return result

    def wave(self,requests,bundle_id,split='train'):
        errors=[]
        with futures.ThreadPoolExecutor(max_workers=boot.POLICY['task_workers'],thread_name_prefix='batch-actor') as pool:
            jobs=[pool.submit(self.solve,i,n,bundle_id,f,split) for i,n,f in requests]
            for job in futures.as_completed(jobs):
                try: job.result()
                except Exception as exc: errors.append(exc)
        if errors: raise errors[0]

    def batch_evidence(self,first,end,destination):
        destination.mkdir(parents=True,exist_ok=True)
        compact={};refs=[]
        for i in range(first,end):
            name=f'item-{i-first+1:02d}';item=destination/name;item.mkdir(exist_ok=True)
            attempts=[]
            for n in range(1,self.used(i)+1):
                root=self.attempt_root(i,n)/'episode_0000';record=self.record(i,n)
                if record:
                    refs.append(record['experience_ref'])
                    code_path=item/f'actor-{n}.py'
                    if not code_path.exists(): code_path.write_text(record['code'])
                    frozen(item/f'feedback-{n}.json',dict(scores=record['scores'],
                        execution_status=record['execution_status'],experience_ref=record['experience_ref']))
                    attempts.append(dict(attempt=n,execution=record['execution_status'],scores=record['scores'],
                        experience_ref=record['experience_ref'],code=f'/input/evidence/{name}/actor-{n}.py'))
                    renders=root/'round_001/evaluation/prediction/renders'
                    if renders.exists() and not (item/f'prediction-{n}.jpg').exists():
                        sheet(sorted(renders.glob('view_*.png')),item/f'prediction-{n}.jpg')
                    log=root/'round_001/execution.log'
                    if log.exists() and not (item/f'execution-{n}.txt').exists():
                        # Error view only. Complete original remains immutable outside agent.
                        (item/f'execution-{n}.txt').write_text(log.read_text(errors='replace')[-8000:])
                else:
                    episode=read(root/'episode.json') if (root/'episode.json').exists() else {}
                    status=episode.get('status','api_skipped')
                    attempts.append(dict(attempt=n,status=status,feedback='No valid scored submission; no model lesson invented'))
                public=root/'retrieval_evidence/reference.jpg'
                if public.exists() and not (item/'reference.jpg').exists(): shutil.copyfile(public,item/'reference.jpg')
            compact[name]=attempts
        return compact,[r for r in refs if r]

    def review(self,batch,phase,first,end,targets):
        stage=batch/f'review-{phase}';stage.mkdir(parents=True,exist_ok=True)
        if (stage/'complete.json').exists(): return read(stage/'complete.json')['answer']
        if (stage/'skipped.json').exists(): return None
        start=stage/'start.json'
        if not start.exists(): write_new(start,dict(parent=digest(self.registry.get())))
        parent=read(start)['parent'];bundle=self.registry.get(parent)
        compact,refs=self.batch_evidence(first,end,stage/'evidence')
        if not refs:
            frozen(stage/'skipped.json',dict(status='no_training_evidence',paid_api_calls=0,
                reason='No scored Train evidence; keep Library and continue next batch'))
            return None
        # All admissible refs are immutable Train evidence. Only current batch's
        # compact feedback enters payload; older bodies stay on disk.
        allowed=sorted(p.stem for p in (self.library.root/'experiences').glob('*.json'))
        history=[]
        for path in sorted((self.root/'batches').glob('*/complete.json'))[-3:]:
            history.append(read(path)['summary'])
        payload=dict(stage='review',batch=first//5+1,phase=phase,
            final=phase==2,attempts={f'item-{i-first+1:02d}':self.used(i) for i in range(first,end)},
            retry_targets=targets,experiences=compact,allowed_evidence_refs=allowed,
            non_retryable_tasks=[key for key,rows in compact.items() if rows and rows[-1].get('status')=='infrastructure_skipped'],
            recent_compressed_summaries=history,library_utf8_bytes=boot.POLICY['library_utf8_bytes'],
            library=dict(bundle=parent,catalog=preview(bundle),files='/input/library/'),
            evidence_files='/input/evidence/item-*/{actor-*.py,feedback-*.json,reference.jpg,prediction-*.jpg}')
        def validate_proposal(proposal):
            if not refs: raise ValueError('No current batch Train evidence available for publication')
            candidate=self.registry.candidate(parent,proposal,allowed)
            bounded_bundle(self.registry.get(candidate))
        try: answer=self.adapter.batch_call(payload,stage/'request',bundle,stage/'evidence',validate_proposal)
        except AgentAttemptsExhausted:
            frozen(stage/'skipped.json',dict(status='api_skipped',reason='Six Evolver sessions exhausted; preserve evidence and continue later batches'))
            return None
        if answer['action']=='update':
            candidate=self.registry.candidate(parent,answer['proposal'],allowed)
            bounded_bundle(self.registry.get(candidate))
            if not refs: raise ValueError('Cannot publish without actual current training evidence')
            evidence=dict(kind='training_experiences',parent=parent,candidate=candidate,
                train_manifest=digest(self.manifest['train']),experience_refs=allowed,
                batch=first//5+1,phase=phase)
            decision=dict(decision='accept',reason=answer['reason'])
            frozen(stage/'publication.json',dict(evidence=evidence,decision=decision))
            current=digest(self.registry.get())
            if current!=candidate: self.registry.publish(candidate,parent,evidence=evidence,decision=decision)
            self.library.index_skills(self.registry.get())
        frozen(stage/'complete.json',dict(parent=parent,bundle=digest(self.registry.get()),answer=answer))
        return answer

    def train(self):
        tasks=self.manifest['train']['tasks']
        for first in range(0,len(tasks),5):
            end=min(first+5,len(tasks));batch=self.root/'batches'/f'{first//5+1:04d}'
            if (batch/'complete.json').exists(): continue
            self.checkpoint();batch.mkdir(parents=True,exist_ok=True)
            start=batch/'start.json'
            if not start.exists(): write_new(start,dict(parent=digest(self.registry.get()),first=first,end=end))
            targets=None;answer=None;summary='Maintenance unavailable; actual evidence retained.'
            for phase in range(3):
                self.checkpoint()
                wave_path=batch/f'wave-{phase}.json'
                if not wave_path.exists():
                    if phase==0: requests=[(i,1,'') for i in range(first,end)]
                    else:
                        requests=[(first+int(row['task'].split('-')[1])-1,
                            self.used(first+int(row['task'].split('-')[1])-1)+1,row['feedback'])
                            for row in answer['retry']]
                    if any(n>3 for _,n,_ in requests): raise ValueError('Retry exceeds three attempts')
                    write_new(wave_path,dict(bundle=digest(self.registry.get()),requests=requests))
                wave=read(wave_path)
                # Once review starts, this wave has fully joined; a publication
                # may already have advanced current. Never rerun against its child.
                if not (batch/f'review-{phase}/start.json').exists():
                    if digest(self.registry.get())!=wave['bundle']: raise ValueError('Unexpected in-wave publication')
                    self.wave(wave['requests'],wave['bundle'])
                answer=self.review(batch,phase,first,end,targets)
                if answer is None: break
                summary=answer['summary']
                if phase==0: targets=[r['task'] for r in answer['retry']]
                if not answer['retry']: break
            for i in range(first,end):
                records=[self.record(i,n) for n in range(1,self.used(i)+1)]
                refs=[r['experience_ref'] for r in records if r and r['experience_ref']]
                if refs:
                    self.library.append_trajectory(dict(split='train',episode_ref=f'TR{i+1:03d}',
                        experience_refs=refs,attempts=self.used(i)))
                frozen(self.root/'steps'/f'{i:04d}'/'complete.json',dict(task=i+1,
                    attempts=self.used(i),completed_scores=sum(r is not None for r in records),
                    experience_refs=refs,reporting='last attempt plus complete attempt history; no oracle best-of'))
            frozen(batch/'complete.json',dict(first=first,end=end,bundle=digest(self.registry.get()),summary=summary))
            self.progress()
        frozen(self.root/'exports/B_post.json',self.registry.get())
        frozen(self.root/'training_complete.json',dict(tasks=len(tasks),bundle=digest(self.registry.get())))

    def test(self):
        bundle=read(self.root/'exports/B_post.json');key=digest(bundle)
        if digest(self.registry.get())!=key: raise ValueError('Training library changed after freeze')
        registry=Registry(self.root/'test/registry');registry.initialize();registry.put(bundle)
        pointer=self.root/'test/registry/current.json'
        if read(pointer)['bundle'] not in {digest(seed_bundle()),key}: raise ValueError('Test library changed')
        atomic(pointer,dict(bundle=key))
        self.prepare_controller('test')
        for first in range(0,len(self.manifest['test']['tasks']),5):
            self.checkpoint()
            pending=[(i,1,'') for i in range(first,min(first+5,len(self.manifest['test']['tasks'])))
                if not (self.attempt_root(i,1,'test')/'summary.json').exists()]
            self.wave(pending,key,'test')
            if digest(registry.get())!=key or list((self.root/'test/library/experiences').glob('*.json')):
                raise ValueError('Test must never learn or modify frozen library')
        scores=[]
        for i in range(len(self.manifest['test']['tasks'])):
            record=self.record(i,1,'test')
            episode=self.attempt_root(i,1,'test')/'episode_0000/episode.json'
            status=read(episode).get('status','api_skipped') if episode.exists() else 'api_skipped'
            scores.append(record['scores'] if record else dict(status=status,metrics={}))
        frozen(self.root/'test_summary.json',dict(bundle=key,scores=aggregate(scores),
            tasks=len(scores),learning_enabled=False,manifest=digest(self.manifest['test'])))

    def run(self):
        with (self.root/'.campaign.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.progress();self.train();self.progress('testing');self.test();self.progress('complete')
