"""Evaluate a supplied learned Library; never invokes training or an Evolver."""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path
import signal
import textwrap
import threading
import time

def artifact():
    import boot
    from three_d_rsi.rsi.store import read,digest
    from three_d_rsi.rsi.registry import validate
    path=boot.RUNTIME.get('library_bundle')
    if not path:raise ValueError('Configure library_bundle explicitly; learned memory is not bundled')
    bundle=read(path);validate(bundle)
    provenance=dict(bundle_digest=digest(bundle),source='explicit library_bundle',training_performed=False)
    return bundle,provenance


def configure():
    import attempt,native,workflow,frozen_integrated,frozen_protocol,frozen_guard
    from three_d_rsi.rsi.official_agent import OfficialAgentAdapter
    from three_d_rsi.rsi.agent_relay import Relay
    if getattr(OfficialAgentAdapter.call,'frozen_configured',False):return
    # Freeze all outer session and transport errors to three retries as well.
    source=textwrap.dedent(inspect.getsource(OfficialAgentAdapter.call))
    if source.count('6 if self.rsi else 1')!=3:raise ValueError('Unexpected retry implementation')
    namespace={}
    exec(compile(source.replace('6 if self.rsi else 1','4 if self.rsi else 1'),__file__+':retry3','exec'),
        OfficialAgentAdapter.call.__globals__,namespace)
    OfficialAgentAdapter.call=namespace['call'];OfficialAgentAdapter.call.frozen_configured=True
    original_relay_init=Relay.__init__
    def init(self,*args,**kwargs):
        kwargs['failure_limit']=min(kwargs.get('failure_limit',4),4)
        return original_relay_init(self,*args,**kwargs)
    Relay.__init__=init
    frozen_protocol.install_ast_lock()
    frozen_guard.enable(native)
    frozen_integrated.install(attempt,native,workflow,frozen_protocol)
    original_adapter_init=native.BatchAdapter.__init__
    def init(self,*args,**kwargs):
        original_adapter_init(self,*args,**kwargs)
        import boot
        self.harness_identity.update(frozen_evaluation=frozen_protocol.REVISION,
            actor_normal_requests=5,separate_evolver=False,task_workers=boot.POLICY['test_task_workers'],scoring_workers=boot.POLICY['scoring_workers'],
            max_session_attempts=4,max_error_retries=3)
    native.BatchAdapter.__init__=init


def record(info,data):
    import boot,launch,frozen_protocol
    from three_d_rsi.rsi.store import digest
    _,provenance=artifact()
    return dict(schema_version='portable-frozen-preflight-1',source=launch.source_identity(),
        runtime=boot.RUNTIME,environment=info,manifest=digest(data),bundle=provenance['bundle_digest'],
        protocol=frozen_protocol.REVISION,actor_normal_requests=5,separate_retrieval_requests=0,
        max_error_retries=3,task_workers=16,scoring_workers=8,learning_enabled=False)


def prepare():
    import boot,launch
    from three_d_rsi.rsi.store import read
    from three_d_rsi.rsi.campaign import frozen
    if (boot.STATE/'identity.json').exists():raise ValueError('Prepare only a new output directory')
    info=launch.setup();artifact();configure()
    data=launch.manifest(boot.RUNTIME['dataset'],read(launch.partition_path()))
    # Probe actual official CLI/tools/budgets offline. No remote key required.
    from frozen_probe import probe
    checked=probe(info)
    frozen(boot.STATE/'frozen-manifest.json',data)
    frozen(boot.STATE/'frozen-preflight.json',record(info,data))
    frozen(boot.STATE/'frozen-native-probe.json',checked)
    print('Frozen evaluation prepared; local official-Harness probe passed; zero paid API calls.')


def refresh():
    import boot
    from three_d_rsi.rsi.store import read
    progress=read(boot.STATE/'progress.json') if (boot.STATE/'progress.json').exists() else {}
    outcome=read(boot.STATE/'outcome.json') if (boot.STATE/'outcome.json').exists() else {}
    boot.LOG.parent.mkdir(parents=True,exist_ok=True)
    boot.LOG.write_text('Frozen learned Agent / Actor retrieval+generation <=5 normal requests\n'
        +time.strftime('%Y-%m-%d %H:%M:%S %z')+'\n'
        +'Status: '+outcome.get('status',progress.get('status','prepared'))+'\n'
        +'Test: '+str(progress.get('evaluation_complete',0))+'/1668 runs, 900 unique Test tasks\n'
        +'Acquire: only Si enabled; Transfer: only Si disabled; Composition: all enabled, Hard only\n'
        +'Training disabled; Evolver disabled; task/scoring concurrency=16/8; error retries<=3\n')


def run():
    import boot,launch
    from three_d_rsi.rsi.store import read,atomic,digest
    from three_d_rsi.rsi.campaign import frozen,PauseRequested
    info=launch.setup();configure();bundle,_=artifact()
    data=read(boot.STATE/'frozen-manifest.json')
    if read(boot.STATE/'frozen-preflight.json')!=record(info,data):
        raise ValueError('Prepared source, runtime, Harness or frozen artifact changed; use independent output')
    if data!=launch.manifest(boot.RUNTIME['dataset'],read(launch.partition_path())):
        raise ValueError('Dataset/index/geometry changed since preparation')
    from native import BatchAdapter
    from workflow import Workflow
    adapter=BatchAdapter(os.environ[boot.RUNTIME.get('base_url_env','DEEPSEEK_BASE_URL')],
        os.environ[boot.RUNTIME.get('api_key_env','DEEPSEEK_API_KEY')],info)
    boot.STATE.mkdir(parents=True,exist_ok=True)
    with (boot.STATE/'.frozen-evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=Workflow(boot.STATE,adapter,data)
        key=runner.registry.put(bundle);pointer=runner.registry.root/'current.json'
        old=read(pointer)['bundle']
        from three_d_rsi.rsi.registry import seed_bundle
        if old not in {key,digest(seed_bundle())}:raise ValueError('Unexpected registry state')
        atomic(pointer,dict(bundle=key));frozen(boot.STATE/'exports/B_post.json',bundle)
        # Imported provenance is separate from local training completion (no fake Train results).
        frozen(boot.STATE/'imported-agent.json',dict(bundle=key,source='bundled learned artifact',training_performed=False))
        for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,runner.request_stop)
        stopped=threading.Event()
        def watch():
            while not stopped.is_set():
                refresh();stopped.wait(60)
        observer=threading.Thread(target=watch,daemon=True);observer.start()
        atomic(boot.STATE/'outcome.json',dict(status='evaluating'))
        try:
            # Infrastructure recovery is finite and preserves Actor cache and quotas.
            while True:
                try:runner.test();break
                except RuntimeError as exc:
                    if 'Retryable scoring infrastructure failure' not in str(exc):raise
                    path=boot.STATE/'scoring_retries.json'
                    used=read(path)['used'] if path.exists() else 0
                    if used>=20:raise
                    atomic(path,dict(used=used+1,error_type=type(exc).__name__))
                    for _ in range(min(60,5*(used+1))):runner.checkpoint();time.sleep(1)
            atomic(boot.STATE/'outcome.json',dict(status='complete'))
        except PauseRequested:
            atomic(boot.STATE/'outcome.json',dict(status='checkpointed'));raise SystemExit(75)
        except Exception:
            atomic(boot.STATE/'outcome.json',dict(status='failed'));raise
        finally:
            stopped.set();observer.join();refresh()


def main():
    # Match rsi-batch's isolated legacy module imports; no workstation path search.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import boot
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['inspect','prepare','run'])
    args=parser.parse_args();os.umask(0o077)
    if args.action=='inspect':
        _,p=artifact();print(json.dumps(p,ensure_ascii=False,indent=2));return
    if args.action=='prepare':prepare()
    else:run()

if __name__=='__main__':main()
