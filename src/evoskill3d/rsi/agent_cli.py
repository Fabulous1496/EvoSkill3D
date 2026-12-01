"""Reproducible official-agent baseline1000 and Train100 -> frozen Test739."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
from .campaign import Campaign,PauseRequested,official_manifest,frozen
from .cli import dataset_manifest
from .official_agent import OfficialAgentAdapter
from .runtime import Controller
from .store import atomic,digest,read


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['preflight','baseline','learn'])
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--runtime',type=Path,required=True);p.add_argument('--agent-config',type=Path,required=True)
    p.add_argument('--binary',type=Path,required=True,help='Actual native official CLI executable; never the npm shim')
    p.add_argument('--companion',type=Path,help='Optional companion ripgrep binary')
    p.add_argument('--partition',type=Path,default=Path(__file__).parents[1]/'configs/official-agent.train100.json')
    p.add_argument('--base-url',required=True);p.add_argument('--api-proxy')
    p.add_argument('--model',help='Other evaluators may override the model; recorded as a distinct experiment identity')
    p.add_argument('--continue-source',help='Explicit audited source epoch migration; exact previous source digest')
    p.add_argument('--limit',type=int,help='Pilot only: first N tasks; never present as a full run')
    a=p.parse_args()
    os.umask(0o077)
    profile=read(a.agent_config);engine=profile['engine']
    required={'engine','model','reasoning_effort','max_output_tokens','session_wall_seconds','max_requests_per_session','training_rounds_per_asset'}
    if set(profile)!=required:p.error('Unexpected agent profile keys')
    if profile['training_rounds_per_asset']!=3:p.error('RSI train attempts must include initial and be at most 3')
    if a.limit is not None and a.limit<1:p.error('Pilot limit must be positive')
    model=a.model or profile['model']
    key=os.environ.get('OPENAI_API_KEY' if engine=='codex' else 'ANTHROPIC_API_KEY')
    if not key:p.error('Set the corresponding API key environment variable; no credentials are written to configs')
    os.environ['RSI_RUNTIME_CONFIG']=str(a.runtime.resolve())
    a.state.mkdir(parents=True,exist_ok=True)
    manifest,authority=official_manifest(a.dataset,read(a.partition),'train_then_test')
    baseline=dataset_manifest(a.dataset)
    # Every baseline task is evaluated without feedback, including original Train.
    original_splits={t['task_id']:t['split'] for t in baseline['tasks']}
    baseline['tasks']=[dict(t,split='test') for t in baseline['tasks']]
    if a.limit:
        if a.command=='learn':p.error('Do not shorten an RSI learning campaign; use preflight/baseline pilot')
        baseline['tasks']=baseline['tasks'][:a.limit]
    adapter=OfficialAgentAdapter(engine=engine,binary=a.binary,companion=a.companion,
        base_url=a.base_url,model=model,api_key=key,max_tokens=profile['max_output_tokens'],
        timeout=profile['session_wall_seconds'],reasoning_effort=profile['reasoning_effort'],
        proxy=a.api_proxy,rsi=a.command=='learn',max_requests=profile['max_requests_per_session'])
    # Actual routing has volatile proxy ports; persist only a credential-free route kind.
    protocol = {'official-agent-train100-1': 'official-agent-100-v1',
                'official-agent-train150-1': 'official-agent-150-v1'}[authority['subset_schema']]
    train_count = len(manifest['train']['tasks'])
    identity=dict(protocol=protocol,profile=dict(profile,model=model),harness=adapter.harness_identity,
        authority=authority,dataset_baseline=digest(baseline),source=Campaign.source_identity(),
        official_split_by_id=original_splits,mode=a.command,limit=a.limit)
    if a.continue_source:
        if a.command!='learn':p.error('Source continuation is limited to RSI')
        from .source_epoch import migrate
        migrate(a.state,a.continue_source,identity)
    frozen(a.state/'experiment.json',identity)
    atomic(a.state/'preflight.json',dict(status='configured',train=train_count,test=739,baseline=len(baseline['tasks']),
        hard_in_training=0,train_attempts=3,test_attempts=1,harness=adapter.harness_identity))
    if a.command=='preflight':
        print(json.dumps(dict(status='configured',train=train_count,test=739,baseline=len(baseline['tasks']))));return
    config=dict(learning_protocol='train_then_test',training_rounds_per_asset=3,autonomous_evolver=True,
                max_role_calls=6000,max_test_role_calls=1600,max_run_seconds=2592000)
    if a.command=='learn':
        runner=Campaign(a.state,adapter,manifest,authority,config)
        stop=runner.request_stop
        run=runner.run
    else:
        config.update(training_rounds_per_asset=1,max_role_calls=2400,autonomous_evolver=True)
        runner=Controller(a.state,adapter,config)
        def stop(*_):adapter.stop_requested=True
        def run():return runner.run(baseline,'baseline1000' if a.limit is None else 'pilot')
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    try:
        while True:
            try:
                result=run();break
            except RuntimeError as exc:
                if 'Retryable scoring infrastructure failure' not in str(exc):raise
                retry=a.state/'scoring_retries.json'
                used=read(retry)['used'] if retry.exists() else 0
                if used>=20:raise
                atomic(retry,dict(used=used+1,maximum=20,last_error_type=type(exc).__name__,unix=time.time()))
                time.sleep(min(300,5*2**min(used,6)))
        atomic(a.state/'outcome.json',dict(status='complete',result=result))
        print(json.dumps(dict(status='complete',state=str(a.state))))
    except PauseRequested:
        atomic(a.state/'outcome.json',dict(status='checkpointed'));raise SystemExit(75)

if __name__=='__main__':main()
