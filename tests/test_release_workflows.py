"""Release invariants: no rebilling, original-code score recovery and frozen masks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image
from three_d_rsi.experiments.direct import DirectAdapter
from three_d_rsi.experiments.reporting import local_detail, means
from three_d_rsi.experiments.settings import DEPLOYMENT, load
from three_d_rsi.rsi.store import atomic, read

ROOT = Path(__file__).resolve().parents[1]


def public(tmp):
    tmp.mkdir()
    Image.new('RGB',(8,8),'red').save(tmp/'view.png')
    atomic(tmp/'cameras.json',dict(cameras=[dict(image='view.png')]))
    (tmp/'instruction.txt').write_text('Reconstruct all calibrated views.')
    return tmp


def test_direct_raw_response_cache_and_no_feedback(tmp_path,monkeypatch):
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_): pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(body)
            assert self.path=='/v1/chat/completions'
            assert 'tools' not in body and 'skill_context' not in json.dumps(body)
            assert 'image_url' in json.dumps(body)
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for value in [dict(model='fixture-model',choices=[dict(index=0,
                delta={'content':'```python\nimport bpy\n```'},finish_reason='stop')],usage={'total_tokens':3})]:
                self.wfile.write(('data: '+json.dumps(value)+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    cfg=dict(model='fixture-model',reasoning_effort='high',base_url_env='FIXTURE_BASE',api_key_env='FIXTURE_KEY')
    monkeypatch.setenv('FIXTURE_BASE',f'http://127.0.0.1:{server.server_port}/v1')
    monkeypatch.setenv('FIXTURE_KEY','fixture-only')
    # Environment proxy settings must not intercept direct inference.
    monkeypatch.setenv('HTTP_PROXY','http://127.0.0.1:1')
    try:
        a=DirectAdapter(cfg);p=public(tmp_path/'public');directory=tmp_path/'actor'
        assert a.call(directory,p)['code']=='import bpy\n'
        assert a.call(directory,p)['code']=='import bpy\n' and len(calls)==1
        assert 'fixture-only' not in (directory/'identity.json').read_text()
        changed=DirectAdapter(dict(cfg,reasoning_effort='low'))
        with pytest.raises(ValueError): changed.call(directory,p)
        assert len(calls)==1
    finally:
        server.shutdown();server.server_close();thread.join()


def test_unresolved_direct_request_is_not_reissued(tmp_path,monkeypatch):
    cfg=dict(model='fixture-model',reasoning_effort='high',base_url_env='FIXTURE_BASE',api_key_env='FIXTURE_KEY')
    monkeypatch.setenv('FIXTURE_BASE','http://127.0.0.1:1/v1');monkeypatch.setenv('FIXTURE_KEY','fixture-only')
    calls=[]
    def disconnected(*args):
        calls.append(1)
        raise TimeoutError('Connection ended after upstream acceptance')
    a=DirectAdapter(cfg);monkeypatch.setattr(a,'request',disconnected)
    p=public(tmp_path/'public')
    with pytest.raises(TimeoutError): a.call(tmp_path/'actor',p)
    with pytest.raises(RuntimeError,match='automatic reissue'): a.call(tmp_path/'actor',p)
    assert calls==[1]


def test_local_detail_retains_zero_and_renormalizes_missing():
    score=dict(status='computed',metrics={},regional_feedback=[
        dict(region_id=0,area_weight=.2,detail_score=0),
        dict(region_id=1,area_weight=.3,detail_score=1),
        dict(region_id=2,area_weight=.5,detail_score=None)])
    assert local_detail(score)==pytest.approx(.6)
    assert means([score,dict(status='code_fail',metrics={})])['metrics']['local_detail']==dict(mean=.6,count=1)


def test_score_recovery_does_not_regenerate_or_execute_again(tmp_path,monkeypatch):
    sys.path.insert(0,str(DEPLOYMENT))
    from three_d_rsi.experiments import baseline
    task=dict(task_id='fixture',public=str(public(tmp_path/'public')),gt=str(tmp_path/'private'),split='test')
    Path(task['gt']).mkdir();(Path(task['gt'])/'gt.json').write_text('{}');(Path(task['gt'])/'gt.npz').write_bytes(b'offline')
    state=tmp_path/'state';state.mkdir();atomic(state/'manifest.json',dict(tasks=[task]))
    atomic(state/'evaluator.json',{})
    monkeypatch.setattr(baseline,'prepare',lambda *a,**kw: None)
    calls=[]
    class Actor:
        def call(self,*args): calls.append('actor');return dict(code='import bpy')
    def execute(code,pub,out,**kwargs):
        assert Path(code).read_text()=='import bpy'
        calls.append('execute');out.mkdir();(out/'prediction.blend').write_bytes(b'fixture')
        return dict(status='complete')
    def score(*args):
        calls.append('score')
        return dict(status='fail' if calls.count('score')==1 else 'computed',metrics={'surface_f1':.8})
    cfg=dict(state=str(state),engine='api',task_workers=1)
    # Preserve the pytest process's signal handlers.
    monkeypatch.setattr(baseline.signal,'signal',lambda *a: None)
    baseline.run(cfg,'direct',actor=Actor(),executor=execute,scorer=score)
    baseline.run(cfg,'direct',actor=Actor(),executor=execute,scorer=score)
    baseline.run(cfg,'direct',actor=Actor(),executor=execute,scorer=score)
    assert calls==['actor','execute','score','score']
    assert read(state/'tasks/fixture/result.json')['status']=='computed'


def test_release_cli_help_without_runtime_keys_or_gpu(tmp_path):
    env={k:v for k,v in os.environ.items() if k not in {'BATCH_RSI_RUNTIME','RSI_RUNTIME_CONFIG'} and 'API_KEY' not in k}
    env['PYTHONPATH']=str(ROOT/'src')
    for workflow in ('direct','harness','train','test'):
        result=subprocess.run([sys.executable,'-m','three_d_rsi.experiments.cli',workflow,'--help'],
            cwd=tmp_path,env=env,text=True,capture_output=True,timeout=20)
        assert result.returncode==0,result.stderr
        assert '--config' in result.stdout


def test_frozen_protocol_masks_and_codex_integrated_attempt_compile(tmp_path):
    code='''
import sys,json
from pathlib import Path
from three_d_rsi.experiments.settings import DEPLOYMENT
sys.path.insert(0,str(DEPLOYMENT))
from frozen_protocol import stages
from three_d_rsi.experiments.codex.workflow import make_test_attempt
partition=json.loads((DEPLOYMENT.parents[1]/'configs/batch-rsi.train100-test900.json').read_text())
manifest={s:dict(tasks=[dict(task_id=r['id'],split=s) for r in partition['partitions'][s]]) for s in ('train','test')}
plan=stages(manifest,partition)
assert len(plan)==11
assert [sum(len(s['tasks']) for s in plan if s['name'].startswith(mode)) for mode in ('acquire','transfer','composition')]==[768,768,132]
for stage in plan:
 disabled=stage['skill_access']['disabled_trees']
 assert len(disabled)==(4 if stage['name'].startswith('acquire') else 1 if stage['name'].startswith('transfer') else 0)
assert callable(make_test_attempt())
import frozen_cli
frozen_cli.configure()
assert callable(__import__('workflow').Workflow.test)
'''
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')};env.pop('BATCH_RSI_RUNTIME',None)
    result=subprocess.run([sys.executable,'-c',code],cwd=tmp_path,env=env,text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr


def test_deployment_rejects_credential_literals(tmp_path):
    path=tmp_path/'config.json';atomic(path,dict(api_key='fixture-not-a-real-key'))
    with pytest.raises(ValueError,match='environment'):load(path)
