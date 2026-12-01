"""Portable contract and workflow checks, separate from actual native validation."""
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_portable_batch_workflow(tmp_path):
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
    env.pop('BATCH_RSI_RUNTIME',None)
    run=subprocess.run([sys.executable,str(ROOT/'tests/batch_behavior_fixture.py')],cwd=tmp_path,
        env=env,capture_output=True,text=True,timeout=90)
    assert run.returncode==0,run.stdout+'\n'+run.stderr
    result=json.loads(run.stdout.strip().splitlines()[-1])
    assert result['status']=='passed' and result['count']==30 and result['paid_api_calls']==0

def test_batch_cli_help_needs_no_runtime_or_credentials(tmp_path):
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
    env.pop('BATCH_RSI_RUNTIME',None)
    run=subprocess.run([sys.executable,'-m','three_d_rsi.rsi.batch_deployment','--help'],
        cwd=tmp_path,env=env,capture_output=True,text=True,timeout=20)
    assert run.returncode==0,run.stderr
    assert 'prepare' in run.stdout and 'run' in run.stdout

def test_batch_partition_is_separate_from_legacy_train100():
    base=ROOT/'src/three_d_rsi/configs'
    original=json.loads((base/'official-agent.train100.json').read_text())
    current=json.loads((base/'batch-rsi.train100-test900.json').read_text())
    assert len(original['partitions']['train'])==100
    assert len(current['partitions']['train'])==100 and len(current['partitions']['test'])==900
    assert current['source_index_sha256']==original['source_index_sha256']
    train=current['partitions']['train'];test=current['partitions']['test']
    assert {r['family'] for r in train}.isdisjoint(r['family'] for r in test)
    assert sum(r['category']=='hardset' for r in train)==0
    assert sum(r['category']=='hardset' for r in test)==132
    assert [r['number'] for r in train]==[f'TR{i:03d}' for i in range(1,101)]
