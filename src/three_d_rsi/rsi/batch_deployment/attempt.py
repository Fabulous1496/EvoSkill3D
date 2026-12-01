"""One scored Actor attempt, with genuine Evolver retrieval and no per-task review."""
import boot
import ast
import fcntl
import hashlib
import shutil
import time
from pathlib import Path
from PIL import Image, ImageDraw
from three_d_rsi.rsi.runtime import (Controller, snapshot_public, verify_public,
    instruction_for, materialize_context, feedback, execution_feedback)
from three_d_rsi.rsi.store import read, write_new, write_bytes_new, digest
from three_d_rsi.rsi.campaign import frozen
from three_d_rsi.resource_budget import receipt as budget_receipt
from memory import context, preview, neighbors
from guided_parallel import TaskController
# The reused dispatcher prepends historical deployment directories. Keep this
# independent entrypoint first, so `launch` resolves to this deployment.
__import__('sys').path.insert(0,str(boot.HERE))


def sheet(images, destination):
    """All views labeled, thumbnails only for Evolver. Actor keeps original RGB."""
    images=list(images)
    if not images: return
    cols=min(4,len(images));rows=(len(images)+cols-1)//cols
    canvas=Image.new('RGB',(cols*192,rows*166),'white');draw=ImageDraw.Draw(canvas)
    for i,path in enumerate(images):
        with Image.open(path) as raw:
            im=raw.convert('RGB');im.thumbnail((188,142))
            x=(i%cols)*192;y=(i//cols)*166
            canvas.paste(im,(x,y));draw.text((x+2,y+144),str(i),fill='black')
    destination.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(destination,'JPEG',quality=72)


class Attempt(TaskController):
    partition_lock=__import__('threading').RLock()
    def __init__(self,*args,number=1,previous=None,directive='',**kwargs):
        super().__init__(*args,**kwargs)
        self.number,self.previous,self.directive=number,previous,directive

    def register_splits(self,manifest):
        with self.partition_lock: return super().register_splits(manifest)

    def episode(self,task,index,bundle_id,frozen_evaluator):
        folder=self.run_root/'episode_0000';folder.mkdir(exist_ok=True)
        if (folder/'episode.json').exists(): return read(folder/'episode.json')
        public=folder/'public'
        if public.exists() and not (folder/'input_hashes.json').exists():
            public.rename(folder/('interrupted-public-'+str(time.time_ns())))
        if not public.exists():
            hashes=snapshot_public(task['public'],public);write_new(folder/'input_hashes.json',hashes)
        hashes=read(folder/'input_hashes.json');verify_public(public,hashes)
        gt=Path(task['gt']).resolve()
        private={k:hashlib.sha256((gt/k).read_bytes()).hexdigest() for k in ('gt.json','gt.npz')}
        frozen(folder/'private_hashes.json',private)
        bundle=self.registry.get(bundle_id);self.library.index_skills(bundle)
        evidence=folder/'retrieval_evidence';evidence.mkdir(exist_ok=True)
        cameras=read(public/'cameras.json')
        if not (evidence/'reference.jpg').exists():
            sheet([public/c['image'] for c in cameras['cameras']],evidence/'reference.jpg')
        frozen(evidence/'cameras.json',cameras)
        payload=dict(stage='retrieve',instruction=instruction_for(self.config),
            library=dict(bundle=bundle_id,first_page=preview(bundle),
                discovery='/input/library/catalog-*.json',graph='/input/library/graph.json',nodes='/input/library/nodes/'),
            reference='/input/evidence/reference.jpg',
            directive=self.directive,attempt=self.number,read_only=task['split']=='test')
        adapter=self.adapter
        selection=adapter.batch_call(payload,folder/'selection',bundle,evidence)
        selected=context(bundle,selection['queries'])
        frozen(folder/'retrieval.json',dict(bundle=bundle_id,seeds=selection['seeds'],
            selected=selection['queries'],graph_paths=selection.get('graph_paths',[]),
            graph_candidates=neighbors(bundle,selection['seeds']),dependency_order=selected['execution_order'],
            invocation_evidence='selection only; code use not instrumented'))
        previous=None
        if self.previous is not None:
            previous=dict(code=self.previous['code'],feedback=dict(feedback=self.directive))
        work=folder/'round_001';work.mkdir(exist_ok=True)
        if not (work/'round.json').exists():
            actor_payload=dict(instruction=instruction_for(self.config),round=self.number,
                skill_context=selected,previous=previous,evolver_guidance=selection['guidance'])
            # guided_actor.actor_input only forwards instruction/previous/skill_context;
            # put explicit Evolver instructions into instruction, not an ignored field.
            actor_payload['instruction']+='\nEvolver guidance: '+selection['guidance']+'\n'+self.directive
            frozen(work/'resource_budget.json',budget_receipt(self.config['actor_timeout_seconds'],
                self.config['geometry_timeout_seconds'],self.config['render_timeout_seconds'],
                self.config['evaluator_timeout_seconds'],self.config['sandbox_memory_gb']))
            answer=self.call('actor',actor_payload,work/'actor',public)
            code=answer['code'];code_path=work/'actor.py'
            if not code_path.exists(): write_bytes_new(code_path,code.encode())
            elif code_path.read_text()!=code: raise ValueError('Actor code changed')
            inp=work/'input'
            if inp.exists() and not (inp/'skills/context.json').exists():
                inp.rename(work/('interrupted-input-'+str(time.time_ns())))
            if not inp.exists(): shutil.copytree(public,inp);materialize_context(inp,selected)
            if not (work/'execution.json').exists():
                if (work/'execution_started.json').exists():
                    with (work/'.execution.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        archive=work/'interrupted'/str(time.time_ns());archive.mkdir(parents=True)
                        for name in ('output','execution.log','execution_started.json'):
                            if (work/name).exists(): shutil.move(work/name,archive/name)
                write_new(work/'execution_started.json',dict(code_sha256=digest(code)))
                try: ast.parse(code)
                except SyntaxError: execution=dict(status='syntax_error',seconds=0)
                else:
                    execution=self.executor(code_path,inp,work/'output',
                        timeout=self.config['actor_timeout_seconds'],memory_gb=self.config['sandbox_memory_gb'])
                write_new(work/'execution.json',execution)
            execution=read(work/'execution.json')
            if execution['status']=='complete':
                prediction=work/'output/prediction.blend'
                if prediction.is_symlink() or not prediction.is_file(): raise ValueError('Invalid prediction')
                from three_d_rsi.rsi.stage_recovery import scoring, checkpoint_adapter
                scores=scoring(self.scorer,gt,prediction,work/'evaluation',self.config,frozen_evaluator,checkpoint=lambda: checkpoint_adapter(self.adapter))
                retry=work/'evaluation/retryable.json'
                if (retry.exists() and read(retry).get('retryable')) or scores.get('status') in {'evaluator_error','verifier_error','verifier_timeout'}:
                    raise RuntimeError('Retryable scoring infrastructure failure; no regeneration')
            else: scores=dict(status='invalid_prediction')
            numeric=feedback(scores)
            experience=None
            if task['split']=='train':
                experience=self.library.append(dict(split='train',round=self.number,
                    episode_ref=digest(str(self.run_root)),bundle_hash=bundle_id,code=code,
                    selected_skills=selected['selected'],invocation_evidence='not_instrumented',
                    execution_status=execution['status'],scores=numeric,
                    lesson='',feedback='',evidence_kind='actor_execution_independent_evaluator'))
            record=dict(round=self.number,bundle_hash=bundle_id,execution_status=execution['status'],
                score_status=numeric['status'],scores=numeric,code=code,code_hash=digest(code),experience_ref=experience)
            write_new(work/'round.json',record)
        record=read(work/'round.json')
        frozen(folder/'private_hashes_after.json',{k:hashlib.sha256((gt/k).read_bytes()).hexdigest() for k in private})
        if read(folder/'private_hashes_after.json')!=private: raise ValueError('GT changed')
        result=dict(task_id=task['task_id'],split=task['split'],bundle_hash=bundle_id,
            rounds=[{k:record[k] for k in ('round','execution_status','score_status','bundle_hash')}],
            experience_refs=[record['experience_ref']] if record['experience_ref'] else [])
        write_new(folder/'episode.json',result)
        return result
