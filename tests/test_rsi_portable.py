"""Portable manifest, transport and deployment regression controls (offline)."""
import io,json
from pathlib import Path
import pytest
from three_d_rsi.rsi import transport
from three_d_rsi.rsi.adapters import ChatAdapter
from three_d_rsi.rsi.cli import dataset_manifest
from three_d_rsi.agent.runtime_config import runtime_config,bootstrap_env
from three_d_rsi.rsi.store import read


class Response(io.BytesIO):
    headers={'Content-Type':'text/event-stream'}


def test_streamed_chat_content_and_usage(monkeypatch,tmp_path):
    chunks=[{'choices':[{'index':0,'delta':{'content':'{"queries":'},'finish_reason':None}]},
            {'choices':[{'index':0,'delta':{'content':'["shape"]}'},'finish_reason':'stop'}]},
            {'choices':[],'usage':{'total_tokens':9}}]
    data=''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n\n'
    class Opener:
        def open(self,request,timeout):
            assert request.full_url=='https://example.invalid/v1/chat/completions'
            assert request.get_header('Authorization')=='Bearer fixture-key'
            assert request.get_header('User-agent')=='Mozilla/5.0'
            return Response(data.encode())
    monkeypatch.setattr(transport,'build_opener',lambda *a:Opener())
    r=transport.api_request('https://example.invalid/v1','fixture-key','chat/completions',{},stream_path=tmp_path/'stream.jsonl')
    assert json.loads(r['choices'][0]['message']['content'])=={'queries':['shape']}
    assert r['choices'][0]['finish_reason']=='stop' and r['usage']['total_tokens']==9
    assert 'fixture-key' not in (tmp_path/'stream.jsonl').read_text()


def test_explicit_api_proxy_overrides_download_bypass(monkeypatch):
    from urllib.request import Request
    monkeypatch.setenv('NO_PROXY','*');monkeypatch.setenv('no_proxy','*')
    def build(handler):
        req=Request('https://example.invalid/v1/chat/completions')
        handler.proxy_open(req,'http://127.0.0.1:17897','https')
        assert req.host=='127.0.0.1:17897'
        assert req._tunnel_host=='example.invalid'
        class Opener:
            def open(self,request,timeout):return Response(b'data: [DONE]\n\n')
        return Opener()
    monkeypatch.setattr(transport,'build_opener',build)
    transport.api_request('https://example.invalid/v1','fixture-key','chat/completions',{},proxy='http://127.0.0.1:17897')
    import os
    assert os.environ['NO_PROXY']=='*' and os.environ['no_proxy']=='*'


def test_interrupted_api_is_not_rebilled(monkeypatch,tmp_path):
    monkeypatch.setenv('OPENAI_API_KEY','fixture-key')
    calls=[]
    def fail(*args,**kwargs):calls.append(1);raise RuntimeError('connection interrupted')
    monkeypatch.setattr(transport,'api_request',fail)
    adapter=ChatAdapter('https://example.invalid/v1','fixture-model')
    with pytest.raises(RuntimeError):adapter.call('plan',{},tmp_path/'call')
    with pytest.raises(RuntimeError,match='no automatic rebilling'):adapter.call('plan',{},tmp_path/'call')
    assert len(calls)==1
    assert 'fixture-key' not in (tmp_path/'call/started.json').read_text()


def test_cached_api_identity_and_cost(monkeypatch,tmp_path):
    monkeypatch.setenv('OPENAI_API_KEY','fixture-key');calls=[]
    def complete(*args,**kwargs):
        calls.append(1)
        return {'choices':[{'finish_reason':'stop','message':{'content':'{"queries":["shape"]}'}}], 'usage':{'total_tokens':3}}
    monkeypatch.setattr(transport,'api_request',complete)
    adapter=ChatAdapter('https://example.invalid/v1','fixture-model')
    assert adapter.call('plan',{},tmp_path/'call')=={'queries':['shape']}
    assert adapter.call('plan',{},tmp_path/'call')=={'queries':['shape']}
    assert len(calls)==1 and read(tmp_path/'call/cost.json')['usage']['total_tokens']==3
    with pytest.raises(ValueError,match='mismatch'):adapter.call('plan',{'changed':True},tmp_path/'call')


@pytest.mark.parametrize('url',['file:///tmp/server','https://name:secret@example.invalid/v1','https://example.invalid/v1?api_key=secret'])
def test_url_cannot_embed_secrets(url):
    with pytest.raises(ValueError):ChatAdapter(url,'fixture-model')


def test_missing_runtime_has_no_execution_fallback(monkeypatch):
    monkeypatch.delenv('RSI_RUNTIME_CONFIG',raising=False)
    with pytest.raises(RuntimeError,match='RSI_RUNTIME_CONFIG'):runtime_config()
    with pytest.raises(RuntimeError):bootstrap_env()


def test_dataset_manifest_keeps_official_split_and_hides_category(tmp_path):
    index=tmp_path/'metadata/all';index.mkdir(parents=True)
    rows=[dict(id='a',family='fa',task_path='data/s1/train/a',category='s1'),dict(id='b',family='fb',task_path='data/hardset/test/b',category='hardset')]
    for split,row in zip(['train','test'],rows):(index/(split+'.jsonl')).write_text(json.dumps(row)+'\n')
    manifest=dataset_manifest(tmp_path)
    assert [x['split'] for x in manifest['tasks']]==['train','test']
    assert all('category' not in x for x in manifest['tasks'])
    assert dataset_manifest(tmp_path,ids=['b'])['tasks'][0]['split']=='test'
    with pytest.raises(ValueError,match='outside'):dataset_manifest(tmp_path,splits=['train'],ids=['b'])
    rows[1]['family']='fa';(index/'test.jsonl').write_text(json.dumps(rows[1])+'\n')
    with pytest.raises(ValueError,match='Family leaks'):dataset_manifest(tmp_path)
