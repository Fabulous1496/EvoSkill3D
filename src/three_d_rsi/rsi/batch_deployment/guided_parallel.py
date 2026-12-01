"""Code-only task runners with independent run locks and shared scoring slots."""
import concurrent.futures as futures
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import boot
from three_d_rsi.rsi.runtime import Controller as SolveController
from three_d_rsi.rsi.runtime import run_blender,score_submission,validate_manifest
from three_d_rsi.rsi.store import read,write_new,atomic,identifier
from three_d_rsi.rsi.campaign import PauseRequested


class Resources:
    def __init__(self, production):
        workers=boot.POLICY['scoring_workers']
        self.slots=threading.BoundedSemaphore(workers)
        self.devices=queue.Queue()
        if production:
            devices=boot.RUNTIME.get('scoring_devices') or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
            if not devices or any(not str(d).strip() for d in devices):
                raise ValueError('Set scoring_devices or CUDA_VISIBLE_DEVICES to allocated GPUs')
            if workers>len(devices):
                raise ValueError('Provide one scoring device entry per worker; repeat explicitly for shared GPUs')
            for device in devices[:workers]:self.devices.put(str(device))

    def execute(self, original, *args, **kwargs):
        with self.slots:return original(*args,**kwargs)

    def score(self, original, gt,prediction,out,config,frozen_evaluator):
        with self.slots:
            if original is not score_submission:
                return original(gt,prediction,out,config,frozen_evaluator)
            device=self.devices.get()
            try:
                payload=dict(gt=str(gt),prediction=str(prediction),out=str(out),config=config,
                             frozen_evaluator=str(frozen_evaluator))
                child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'score'],
                    input=json.dumps(payload),text=True,capture_output=True,
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':device})
                if child.returncode:
                    Path(out).parent.joinpath('parallel_helper_error.log').write_text(child.stderr[-20000:])
                    raise RuntimeError('Retryable scoring infrastructure failure; parallel helper output retained')
                return json.loads(child.stdout)
            finally:self.devices.put(device)


class TaskController(SolveController):
    partition_lock=threading.Lock()
    calls_lock=threading.Lock()

    def __init__(self,*args,resources=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.resources=resources or Resources(self.scorer is score_submission)
        executor,scorer=self.executor,self.scorer
        self.executor=lambda *a,**kw:self.resources.execute(executor,*a,**kw)
        self.scorer=lambda *a,**kw:self.resources.score(scorer,*a,**kw)
        self._test_pool=None

    def register_splits(self,manifest):
        with self.partition_lock:
            return super().register_splits(manifest)

    def _call_once(self,*args,**kwargs):
        # Per-run budgets have one task except read-only Test. Reserve Test markers
        # under a short lock, then perform inference outside that lock.
        from three_d_rsi.rsi.store import digest
        role,payload,directory=args[:3]
        with self.calls_lock:
            if time.time()-self.started>self.config['max_run_seconds']:
                raise RuntimeError('Run wall budget exhausted')
            marker=self.run_root/'calls'/(digest(str(directory.relative_to(self.run_root)))+'.json')
            if not (directory/'response.json').exists() and not marker.exists():
                if len(list((self.run_root/'calls').glob('*.json')))>=self.config['max_role_calls']:
                    raise RuntimeError('Role-call budget exhausted')
                write_new(marker,dict(role=role,directory=str(directory.relative_to(self.run_root))))
        return super()._call_once(*args,**kwargs)

    def run(self,manifest,run_id,candidate_bundle=None):
        # Original Controller.run, with the lock scoped to this task run. The
        # campaign owns the train-wide lock until every worker has joined.
        validate_manifest(manifest)
        for task in manifest['tasks']:
            task_root=Path(task['gt']).resolve().parent
            public=Path(task['public']).resolve()
            if any(self.root.is_relative_to(p) or p.is_relative_to(self.root) for p in [task_root,public]):
                raise ValueError('State must be outside task data')
        self.run_root=self.root/'runs'/identifier(run_id)
        self.run_root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (self.run_root/'.controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            owner=dict(adapter=self.adapter_identity,config=self.config,runtime=self.runtime_identity)
            owner_path=self.root/'owner.json'
            if owner_path.exists():
                if read(owner_path)!=owner:raise ValueError('State owner/model/configuration changed; use separate state')
            else:write_new(owner_path,owner)
            self.register_splits(manifest)
            if candidate_bundle is not None:
                self.registry.get(candidate_bundle)
                if any(t['split']!='dev' for t in manifest['tasks']):
                    raise ValueError('Unpublished candidates may run only on development tasks')
            clock=self.run_root/'active_time.json'
            consumed=read(clock)['seconds'] if clock.exists() else 0.
            self.started=time.time()-consumed
            entered=time.monotonic()
            try:return self._run(manifest,candidate_bundle)
            finally:atomic(clock,dict(seconds=consumed+time.monotonic()-entered))

if __name__=='__main__':
    assert sys.argv[1:]==['score']
    print(json.dumps(score_submission(**json.loads(sys.stdin.read()))))
