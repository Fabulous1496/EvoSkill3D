import json
import pytest
from three_d_rsi.rsi.sdk_adapter import ResponsesAdapter

def test_responses_adapter_reuses_saved_call_and_known_usage(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    adapter=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def request(*args,**kwargs):
        calls.append(1)
        return dict(choices=[dict(finish_reason='stop',message={'content':'{"queries":["box"]}'})],usage={'total_tokens':20},returned_models=['gpt-6-astra'])
    monkeypatch.setattr(adapter.transport,'api_request',request)
    assert adapter.call('plan',{},tmp_path/'plan')=={'queries':['box']}
    assert adapter.call('plan',{},tmp_path/'plan')=={'queries':['box']} and len(calls)==1
    assert json.loads((tmp_path/'plan/cost.json').read_text())['usage']['total_tokens']==20

def test_failed_live_call_is_costed_and_never_automatically_rebilled(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    adapter=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def failure(*args,**kwargs):calls.append(1);raise RuntimeError('fixture interrupted')
    monkeypatch.setattr(adapter.transport,'api_request',failure)
    with pytest.raises(RuntimeError):adapter.call('plan',{},tmp_path/'plan')
    with pytest.raises(RuntimeError,match='Unresolved'):adapter.call('plan',{},tmp_path/'plan')
    assert len(calls)==1
    cost=json.loads((tmp_path/'plan/cost.json').read_text());assert cost['seconds']>=0 and cost['usage'] is None

def test_failed_response_with_null_output_preserves_terminal_status():
    from io import StringIO
    from types import SimpleNamespace
    from three_d_rsi.rsi.responses_stream import consume
    class Event:
        type='response.failed'
        def model_dump(self,**kwargs):
            return {'type':self.type,'response':{'status':'failed','output':None,'usage':None}}
    class Stream:
        def __enter__(self):return iter([Event()])
        def __exit__(self,*args):pass
    client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs:Stream()))
    result=consume(client,{},StringIO(),lambda value:None)
    assert result['response_status']=='failed' and result['finish_reason'] is None
    assert result['text']=='' and result['usage'] is None

def test_saved_exact_duplicate_json_is_reused_without_another_api_call(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture');adapter=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    text='{"inspect_views":[{"region_id":8,"direction":[0,-1,0]}]}'
    def request(*args,**kwargs):
        calls.append(1);return dict(choices=[dict(finish_reason='stop',message={'content':text+text})],usage={'total_tokens':20},returned_models=['gpt-6-astra'])
    monkeypatch.setattr(adapter.transport,'api_request',request)
    assert adapter.call('evolver',{},tmp_path/'call')==json.loads(text)
    assert adapter.call('evolver',{},tmp_path/'call')==json.loads(text) and len(calls)==1

@pytest.mark.parametrize('text',['{"feedback":"a"}{"feedback":"b"}','{}{}{}','{} trailing'])
def test_conflicting_or_excessive_json_is_not_silently_truncated(text):
    from three_d_rsi.rsi.adapters import parse_json_response
    with pytest.raises((ValueError,json.JSONDecodeError)):parse_json_response(text)


def test_wrong_returned_model_is_not_used(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    a=ResponsesAdapter('https://example.invalid/v1','expected-model')
    monkeypatch.setattr(a.transport,'api_request',lambda *args,**kwargs:dict(
        choices=[dict(finish_reason='stop',message={'content':'{}'})],usage=None,returned_models=['different-model']))
    with pytest.raises(ValueError,match='Returned model'):a.call('plan',{},tmp_path/'request')


def test_terminal_stream_recovers_without_new_model_request(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    a=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def interrupted(*args,**kwargs):
        calls.append(1)
        event=dict(type='response.completed',response=dict(status='completed',model='gpt-6-astra',
            output=[dict(type='message',content=[dict(type='output_text',text='{"queries":["box"]}')])],usage={'total_tokens':20}))
        kwargs['stream_path'].write_text(json.dumps(event)+'\n')
        raise RuntimeError('crash after durable terminal event')
    monkeypatch.setattr(a.transport,'api_request',interrupted)
    assert a.call('plan',{},tmp_path/'request')=={'queries':['box']}
    assert a.call('plan',{},tmp_path/'request')=={'queries':['box']}
    assert len(calls)==1


def test_reordered_nested_payload_reuses_canonical_request(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','fixture')
    adapter=ResponsesAdapter('https://example.invalid/v1','gpt-6-astra');calls=[]
    def request(*args,**kwargs):
        calls.append(1)
        return dict(choices=[dict(finish_reason='stop',message={'content':'{"queries":["box"]}'})],usage={'total_tokens':20},returned_models=['gpt-6-astra'])
    monkeypatch.setattr(adapter.transport,'api_request',request)
    payload={'z':{'b':1,'a':2},'a':3}
    adapter.call('plan',payload,tmp_path/'plan')
    loaded=json.loads(json.dumps(payload,sort_keys=True))
    assert adapter.call('plan',loaded,tmp_path/'plan')=={'queries':['box']}
    assert len(calls)==1
    loaded['z']['b']=4
    with pytest.raises(ValueError,match='Cached request mismatch'):
        adapter.call('plan',loaded,tmp_path/'plan')
    assert len(calls)==1
