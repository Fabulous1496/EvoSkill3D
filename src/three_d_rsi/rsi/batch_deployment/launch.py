"""Prepare and run the portable, isolated experimental batch RSI deployment."""
import boot
import argparse
import hashlib
import os
from pathlib import Path
import signal
import threading
import time
from three_d_rsi.rsi.store import read, atomic, digest
from three_d_rsi.rsi.campaign import frozen, PauseRequested


def partition_path():
    return Path(__file__).resolve().parents[2]/'configs/batch-rsi.train100-test900.json'


def manifest(dataset,partition):
    """Frozen ID lists, validated index hashes and family/geometry disjointness."""
    from three_d_rsi.rsi.cli import dataset_manifest
    from three_d_rsi.rsi.boundaries import validate_manifest
    from collections import Counter
    dataset=Path(dataset).resolve()
    for split,expected in partition['source_index_sha256'].items():
        path=dataset/'metadata/all'/(split+'.jsonl')
        compatible=[expected]+[variant[split] for variant in partition.get('compatible_source_index_sha256',[])]
        if hashlib.sha256(path.read_bytes()).hexdigest() not in compatible:
            raise ValueError('Official dataset index changed: '+split)
    all_tasks={t['task_id']:t for t in dataset_manifest(dataset)['tasks']}
    if len(all_tasks)!=1000: raise ValueError('Expected 1000 distinct official tasks')
    chosen=partition['partitions']
    if len(chosen['train'])!=100 or len(chosen['test'])!=900:
        raise ValueError('Expected frozen Train100/Test900')
    if Counter(r['category'] for r in chosen['train'])!={f's{i}':20 for i in range(1,6)}:
        raise ValueError('Train must contain 20 tasks for each of S1–S5, no Hard')
    if {r['id'] for r in chosen['train']} & {r['id'] for r in chosen['test']}:
        raise ValueError('Training and test IDs overlap')
    result={split:dict(schema_version='rsi-tasks-0.1',tasks=[dict(all_tasks[r['id']],split=split)
        for r in chosen[split]]) for split in ('train','test')}
    if any(all_tasks[r['id']]['split']!='train' for r in chosen['train']):
        raise ValueError('Training selected an official Test task')
    if any(all_tasks[r['id']]['family']!=r['family'] for split in chosen for r in chosen[split]):
        raise ValueError('Partition family identity changed')
    validate_manifest(dict(schema_version='rsi-tasks-0.1',tasks=result['train']['tasks']+result['test']['tasks']))
    geometry={}
    for split,group in result.items():
        for task in group['tasks']:
            key=hashlib.sha256((Path(task['gt'])/'gt.npz').read_bytes()).hexdigest()
            if key in geometry and geometry[key]!=split: raise ValueError('Geometry leaks across splits')
            geometry[key]=split
    return result


def source_identity():
    return digest({str(p.relative_to(boot.SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((boot.SOURCE/'three_d_rsi').rglob('*')) if p.is_file() and p.suffix in {'.py','.json'}})


def setup():
    if boot.CONFIG_PATH is None: raise ValueError('Set BATCH_RSI_RUNTIME to a local runtime JSON')
    for name in list(os.environ):
        if name.lower() in {'http_proxy','https_proxy','all_proxy'}: os.environ.pop(name)
    os.environ.update(NO_PROXY='*',no_proxy='*',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        RSI_RUNTIME_CONFIG=boot.RUNTIME['runtime_config'])
    if boot.RUNTIME.get('hf_home'): os.environ['HF_HOME']=boot.RUNTIME['hf_home']
    from three_d_rsi.agent.runtime_config import runtime_config
    runtime_config()  # Never weaken sandbox bootstrap validation.
    import environment
    return environment.verify()


def prepare():
    info=setup();boot.REPORT.mkdir(parents=True,exist_ok=True)
    if (boot.STATE/'identity.json').exists():
        raise ValueError('Prepare only a new empty study; resume existing work with run, preserving preflight')
    source=source_identity();partition=read(partition_path())
    data=manifest(boot.RUNTIME['dataset'],partition)
    from probe import native_probe
    probe=native_probe(info)
    record=dict(schema_version='portable-batch-preflight-1',status='passed',source=source,
        runtime=boot.RUNTIME,policy=boot.POLICY,partition=digest(partition),manifest=digest(data),
        environment=info,native=probe)
    frozen(boot.STATE/'manifest.json',data)
    frozen(boot.STATE/'preflight.json',record)
    print('Preflight passed: official dsh native tools/images and both role budgets; zero paid API calls.')


def run():
    info=setup();preflight=read(boot.STATE/'preflight.json')
    if preflight['status']!='passed' or preflight['source']!=source_identity() or preflight['runtime']!=boot.RUNTIME:
        raise ValueError('Preflight source/runtime changed; use an independent study')
    if preflight['environment']!=info or preflight['policy']!=boot.POLICY:
        raise ValueError('Installed Harness/tools or protocol changed; do not silently resume')
    data=read(boot.STATE/'manifest.json')
    if digest(data)!=preflight['manifest'] or digest(read(partition_path()))!=preflight['partition']:
        raise ValueError('Frozen partition or manifest changed')
    from native import BatchAdapter
    base=os.environ[boot.RUNTIME.get('base_url_env','DEEPSEEK_BASE_URL')]
    key=os.environ[boot.RUNTIME.get('api_key_env','DEEPSEEK_API_KEY')]
    adapter=BatchAdapter(base,key,info)
    from workflow import Workflow
    runner=Workflow(boot.STATE,adapter,data)
    frozen(boot.STATE/'deployment.json',preflight)
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT): signal.signal(sig,runner.request_stop)
    stopped=threading.Event()
    from monitor import refresh
    def monitor():
        while not stopped.is_set():
            try: refresh()
            except (OSError,ValueError): pass
            stopped.wait(60)
    observer=threading.Thread(target=monitor,daemon=True);observer.start()
    try:
        while True:
            try: runner.run();break
            except RuntimeError as exc:
                if 'Retryable scoring infrastructure failure' not in str(exc): raise
                path=boot.STATE/'scoring_retries.json';used=read(path)['used'] if path.exists() else 0
                if used>=20: raise
                atomic(path,dict(used=used+1,error_type=type(exc).__name__,time=time.time()))
                for _ in range(min(60,5*(used+1))): runner.checkpoint();time.sleep(1)
        atomic(boot.STATE/'outcome.json',dict(status='complete'))
    except PauseRequested:
        atomic(boot.STATE/'outcome.json',dict(status='checkpointed'));raise SystemExit(75)
    finally:
        stopped.set();observer.join();refresh()


def main():
    parser=argparse.ArgumentParser(description='Experimental official-dsh batch RSI: Train100 -> frozen Test900')
    parser.add_argument('action',choices=('prepare','run'),help='prepare: offline native Harness fixture; run: paid study/resume')
    args=parser.parse_args();os.umask(0o077)
    if args.action=='prepare': prepare()
    else: run()
