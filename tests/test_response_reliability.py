import json
from pathlib import Path
import pytest
from three_d_rsi.rsi.reliability import validated_call, ResponseRetriesExhausted, ResponseFormatError, validate_response
from three_d_rsi.rsi.store import read, write_new
from three_d_rsi.rsi.sdk_adapter import ResponsesAdapter
from three_d_rsi.rsi.campaign import BudgetAdapter
from three_d_rsi.rsi.runtime import Controller
from test_rsi import RecordingAdapter, execute, score, task

PAYLOAD=dict(round=1,skill_context=dict(skills={},tools={}))
GOOD=dict(code='x=1\n',used_skills=[],summary='Build body')

class Stored:
    def __init__(self,answers):self.answers=answers;self.calls=[]
    def call(self,role,payload,directory,public=None):
        directory=Path(directory)
        if (directory/'response.json').exists():return read(directory/'response.json')
        self.calls.append((role,payload));answer=self.answers[min(len(self.calls)-1,len(self.answers)-1)]
        write_new(directory/'response.json',answer);write_new(directory/'cost.json',dict(usage={'total_tokens':10},seconds=1))
        return answer

def test_missing_fields_corrected_and_restart_reuses_all_evidence(tmp_path):
    a=Stored([{'code':'x=1\n'},GOOD]);root=tmp_path/'actor'
    assert validated_call(a.call,'actor',PAYLOAD,root)==GOOD
    original=(root/'response.json').read_bytes()
    assert a.calls[1][1]['harness_format_feedback']['preserve_code']=='x=1\n'
    assert validated_call(a.call,'actor',PAYLOAD,root)==GOOD
    assert len(a.calls)==2 and (root/'response.json').read_bytes()==original
    assert sum(read(p)['usage']['total_tokens'] for p in root.rglob('cost.json'))==20

def test_format_repair_cannot_improve_valid_code(tmp_path):
    a=Stored([{'code':'x=1\n'},dict(GOOD,code='x=2\n'),GOOD])
    assert validated_call(a.call,'actor',PAYLOAD,tmp_path/'a')==GOOD
    assert len(a.calls)==3

def test_exhaustion_durable_and_global_budget_counts_every_request(tmp_path):
    a=Stored([{'code':'x=1\n'}]);budget=BudgetAdapter(a,tmp_path,3)
    for _ in range(2):
        with pytest.raises(ResponseRetriesExhausted):validated_call(budget.call,'actor',PAYLOAD,tmp_path/'a')
    assert len(a.calls)==3 and len(list((tmp_path/'calls').glob('*.json')))==3
    with pytest.raises(RuntimeError,match='budget exhausted'):
        validated_call(budget.call,'actor',PAYLOAD,tmp_path/'b')

def test_bad_input_or_rejection_evidence_cannot_be_rebound(tmp_path):
    a=Stored([{'code':'x=1\n'},GOOD]);root=tmp_path/'a'
    validated_call(a.call,'actor',PAYLOAD,root)
    with pytest.raises(ValueError,match='evidence or input changed'):
        validated_call(a.call,'actor',dict(PAYLOAD,round=2),root)

def test_double_escaped_separator_is_format_error_but_python_bug_is_not():
    with pytest.raises(ResponseFormatError,match='double-escaped'):
        validate_response('actor',PAYLOAD,dict(GOOD,code='import bpy\\nx=1'))
    validate_response('actor',PAYLOAD,dict(GOOD,code='x=('))
    validate_response('actor',PAYLOAD,dict(GOOD,code="x='\\n'"))

def test_actor_exhaustion_fails_one_dev_episode_and_continues(tmp_path):
    class BadFirst(RecordingAdapter):
        def call(self,role,payload,directory,public=None):
            if role=='actor' and 'episode_0000' in str(directory):
                p=Path(directory)/'response.json'
                if not p.exists():write_new(p,dict(code='x=1'))
                return read(p)
            return super().call(role,payload,directory,public)
    calls=[]
    def guarded(*args,**kwargs):calls.append(1);return execute(*args,**kwargs)
    c=Controller(tmp_path/'state',BadFirst(),executor=guarded,scorer=score)
    m=dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path,'a',split='dev',family='a'),task(tmp_path,'b',split='dev',family='b')])
    result=c.run(m,'dev')
    assert len(result['episodes'])==2 and len(calls)==1
    failed=read(c.run_root/'episode_0000/round_001/round.json')
    assert failed['execution_status']=='invalid_actor_response' and failed['score_status']=='fail'
    old=len(list(c.run_root.rglob('rejection.json')))
    c.run(m,'dev');assert len(calls)==1 and len(list(c.run_root.rglob('rejection.json')))==old==3

def test_known_temporary_transport_retries_and_preserves_costs(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture');monkeypatch.setattr('three_d_rsi.rsi.reliability.time.sleep',lambda _:None)
    a=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    class Busy(Exception):status_code=429
    def request(*args,**kwargs):
        calls.append(1)
        if len(calls)==1:raise Busy()
        return dict(choices=[dict(finish_reason='stop',message={'content':'{"queries":["body"]}'})],usage={'total_tokens':10},returned_models=['gpt-6-astra'])
    monkeypatch.setattr(a.transport,'api_request',request)
    assert validated_call(a.call,'plan',{},tmp_path/'p')=={'queries':['body']}
    assert len(calls)==2 and len(list(tmp_path.rglob('cost.json')))==2

def test_ambiguous_stream_and_model_mismatch_never_reissued(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture');a=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def interrupted(*args,**kwargs):calls.append(1);kwargs['stream_path'].write_text('{}\n');raise RuntimeError('broken stream')
    monkeypatch.setattr(a.transport,'api_request',interrupted)
    with pytest.raises(RuntimeError):validated_call(a.call,'plan',{},tmp_path/'p')
    with pytest.raises(RuntimeError,match='Unresolved'):validated_call(a.call,'plan',{},tmp_path/'p')
    assert len(calls)==1
    monkeypatch.setattr(a.transport,'api_request',lambda *args,**kwargs:dict(choices=[dict(finish_reason='stop',message={'content':'{}'})],usage=None,returned_models=['wrong-model']))
    with pytest.raises(ValueError,match='Returned model'):validated_call(a.call,'plan',{},tmp_path/'wrong')
    assert not (tmp_path/'wrong/retries').exists()

def test_bad_json_is_corrected_without_overwriting_raw_response(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture');a=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def request(*args,**kwargs):
        calls.append(1);text='{' if len(calls)==1 else '{"queries":["body"]}'
        return dict(choices=[dict(finish_reason='stop',message={'content':text})],usage={'total_tokens':10},returned_models=['gpt-6-astra'])
    monkeypatch.setattr(a.transport,'api_request',request)
    assert validated_call(a.call,'plan',{},tmp_path/'p')=={'queries':['body']}
    assert read(tmp_path/'p/response.json')['choices'][0]['message']['content']=='{'

def test_provider_safety_rejection_is_not_auto_retried(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture');a=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra')
    monkeypatch.setattr(a.transport,'api_request',lambda *args,**kwargs:dict(choices=[dict(finish_reason=None,message={'content':''})],usage=None,returned_models=['gpt-6-astra'],response_status='failed',provider_error={'code':'safety_violation'}))
    with pytest.raises(RuntimeError,match='Provider rejected'):validated_call(a.call,'actor',PAYLOAD,tmp_path/'a')
    assert not (tmp_path/'a/retries').exists()

def test_transport_eight_attempts_durable_and_cooldown_accounted(tmp_path,monkeypatch):
    from three_d_rsi.rsi import reliability as r
    clock=[1000.];waits=[];calls=[]
    monkeypatch.setattr(r.time,'time',lambda:clock[0])
    def sleep(seconds):waits.append(seconds);clock[0]+=seconds
    monkeypatch.setattr(r.time,'sleep',sleep)
    class Busy:
        def call(self,role,payload,directory,public=None):
            calls.append(str(directory));raise r.RetryableTransportError('Explicit provider rate-limit rejection')
    adapter=BudgetAdapter(Busy(),tmp_path,20)
    for _ in range(2):
        with pytest.raises(r.RetryableTransportError,match='exhausted'):
            validated_call(adapter.call,'plan',{},tmp_path/'plan')
    assert len(calls)==len(list((tmp_path/'calls').glob('*.json')))==8
    assert sum(waits)==1350 and max(waits)<=30
    assert len(list((tmp_path/'plan').rglob('rejection.json')))==8

def test_cooldown_survives_interruption_without_resetting_deadline(tmp_path,monkeypatch):
    from three_d_rsi.rsi import reliability as r
    clock=[100.];calls=[]
    monkeypatch.setattr(r.time,'time',lambda:clock[0])
    def call(role,payload,directory,public=None):
        calls.append(str(directory))
        if len(calls)==1:raise r.RetryableTransportError('rate limit')
        return {'queries':['body']}
    def interrupted(seconds):clock[0]+=10;raise KeyboardInterrupt()
    monkeypatch.setattr(r.time,'sleep',interrupted)
    with pytest.raises(KeyboardInterrupt):validated_call(call,'plan',{},tmp_path/'plan')
    evidence=(tmp_path/'plan/rejection.json').read_bytes();waits=[]
    def sleep(seconds):waits.append(seconds);clock[0]+=seconds
    monkeypatch.setattr(r.time,'sleep',sleep)
    assert validated_call(call,'plan',{},tmp_path/'plan')=={'queries':['body']}
    assert sum(waits)==20 and len(calls)==2
    assert (tmp_path/'plan/rejection.json').read_bytes()==evidence

def test_legacy_three_transport_rejections_continue_at_four_without_rebilling(tmp_path,monkeypatch):
    from three_d_rsi.rsi import reliability as r
    from three_d_rsi.rsi.store import digest
    root=tmp_path/'plan';before={}
    for i in range(3):
        d=root if i==0 else root/'retries'/f'{i:02d}'
        write_new(d/'rejection.json',dict(kind='transport',error='rate limit',answer=None,payload_hash=digest(dict(role='plan',payload={})),response_sha256=None,attempt=i,unix=1))
        before[d/'rejection.json']=(d/'rejection.json').read_bytes()
    calls=[]
    def call(role,payload,directory,public=None):calls.append(directory);return {'queries':['body']}
    assert validated_call(call,'plan',{},root)=={'queries':['body']}
    assert calls==[root/'retries/03']
    assert all(p.read_bytes()==v for p,v in before.items())

def test_transport_failures_do_not_consume_format_correction_allowance(tmp_path,monkeypatch):
    from three_d_rsi.rsi import reliability as r
    monkeypatch.setattr(r.time,'sleep',lambda _:None)
    calls=[]
    def call(role,payload,directory,public=None):
        calls.append(payload)
        if len(calls) in {1,3,5}:raise r.RetryableTransportError('busy')
        return {'code':'x=1\n'} if len(calls)<6 else GOOD
    assert validated_call(call,'actor',PAYLOAD,tmp_path/'actor')==GOOD
    assert len(calls)==6 and calls[-1]['harness_format_feedback']['preserve_code']=='x=1\n'
