import json
from pathlib import Path
import pytest
from three_d_rsi.rsi.agent_relay import Relay,audit_response
from three_d_rsi.rsi.official_agent import OfficialAgentAdapter,AgentAttemptsExhausted,cli_arguments,parse_final
from three_d_rsi.rsi.store import read,write_new
from three_d_rsi.rsi.train150 import build,validate


def dataset(tmp_path):
    base=tmp_path/'data';(base/'metadata/all').mkdir(parents=True)
    # Fixed official split sizes; selection does not depend on model outputs.
    train=[dict(id=f't{i:03d}',category='s'+str(i%5+1),family=f'ft{i}') for i in range(261)]
    test=[dict(id=f'e{i:03d}',category='hardset' if i<132 else 's'+str(i%5+1),family=f'fe{i}') for i in range(739)]
    for key,rows in [('train',train),('test',test)]:
        (base/f'metadata/all/{key}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    return base


def test_subset_is_exact_reproducible_disjoint_and_no_hard(tmp_path):
    root=dataset(tmp_path);a=build(root);assert a==build(root)
    assert validate(root,a)==dict(train=150,excluded=111,test=739,hard_test=132,partition_hash=validate(root,a)['partition_hash'])
    assert a['partitions']['train'][0]['number']=='TR001' and a['partitions']['train'][-1]['number']=='TR150'
    a['partitions']['train'][0]['category']='hardset'
    with pytest.raises(ValueError):validate(root,a)


def test_subset_rejects_changed_index_and_duplicate(tmp_path):
    root=dataset(tmp_path);a=build(root)
    a['partitions']['excluded'][0]=a['partitions']['train'][0]
    with pytest.raises(ValueError,match='partition'):validate(root,a)
    a=build(root);p=root/'metadata/all/test.jsonl';p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='hash'):validate(root,a)


def stream(tmp_path,items):
    path=tmp_path/'events.sse';path.write_text(''.join('data: '+json.dumps(v)+'\n\n' for v in items));return path


def test_wire_audit_requires_terminal_identity_and_retains_unknown(tmp_path):
    p=stream(tmp_path,[dict(type='response.created',response=dict(model='gpt-6-astra'))])
    assert audit_response(p,'codex','gpt-6-astra')==dict(terminal=False,identity_verified=True,returned_models=['gpt-6-astra'],usage=None)
    p=stream(tmp_path,[dict(type='response.completed',response=dict(model='other',status='completed',usage=dict(input_tokens=4,output_tokens=2)))])
    result=audit_response(p,'codex','gpt-6-astra')
    assert result['identity_verified'] is False and result['usage']['total_tokens']==6


def test_claude_usage_counts_cache_tokens_separately(tmp_path):
    p=stream(tmp_path,[dict(type='message_start',message=dict(model='claude-opus-5-5',usage=dict(input_tokens=2,cache_read_input_tokens=7))),
                       dict(type='message_delta',usage=dict(output_tokens=3)),dict(type='message_stop')])
    r=audit_response(p,'claude','claude-opus-5-5');assert r['terminal'] and r['usage']['total_tokens']==12


def adapter(monkeypatch,rsi):
    monkeypatch.setattr('three_d_rsi.rsi.official_agent.binary_identity',lambda _:dict(version='fixture',sha256='fixture'))
    return OfficialAgentAdapter(engine='codex',binary='/usr/bin/false',base_url='https://api.example.invalid/v1',
        model='gpt-6-astra',api_key='fixture-never-sent',rsi=rsi)


def test_rsi_all_errors_share_six_durable_sessions_and_resume_does_not_reset(tmp_path,monkeypatch):
    a=adapter(monkeypatch,True);calls=[]
    def fail(*args):calls.append(1);raise KeyError('test only')
    monkeypatch.setattr(a,'_session',fail)
    for _ in range(2):
        with pytest.raises(AgentAttemptsExhausted):a.call('plan',{},tmp_path/'state')
    assert len(calls)==6 and len(list((tmp_path/'state').glob('agent_attempts/*/error.json')))==6


def test_baseline_does_not_repeat_unknown_and_cache_is_immutable(tmp_path,monkeypatch):
    a=adapter(monkeypatch,False);calls=[]
    def result(*args):calls.append(1);return dict(queries=['shape'])
    monkeypatch.setattr(a,'_session',result)
    assert a.call('plan',{},tmp_path/'state')==a.call('plan',{},tmp_path/'state')==dict(queries=['shape'])
    assert len(calls)==1
    with pytest.raises(ValueError,match='changed'):a.call('plan',dict(other=True),tmp_path/'state')


def test_claude_failed_result_cannot_be_accepted(tmp_path):
    path=tmp_path/'events';path.write_text(json.dumps(dict(type='result',subtype='success',is_error=True,result='{}')))
    with pytest.raises(ValueError):parse_final('claude',tmp_path,path)
    path.write_text(json.dumps(dict(type='result',subtype='success',is_error=False,result='{"queries":["x"]}')))
    assert parse_final('claude',tmp_path,path)==dict(queries=['x'])


def test_official_tools_are_enabled_and_fallback_models_not_used():
    codex=cli_arguments('codex','gpt-6-astra','high',['/input/view_000.png'])
    claude=cli_arguments('claude','claude-opus-5-5','high',[])
    assert '--image' in codex and '--bare' in claude and '--fallback-model' not in claude
    assert 'Read,Write,Edit,Bash,Glob,Grep' in claude


def test_relay_rejects_wrong_model_without_upstream_call(tmp_path):
    import socket
    path=tmp_path/'relay.sock'
    with Relay(path,tmp_path/'wire',base_url='https://api.example.invalid/v1',api_key='never-sent',model='fixed',engine='claude'):
        body=json.dumps(dict(model='other')).encode()
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(str(path));s.sendall(b'POST /v1/messages?beta=true HTTP/1.0\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
            response=s.recv(4096)
        assert b'403' in response
    assert not list((tmp_path/'wire').glob('*/started.json'))


def test_api_skip_retains_test_denominator_and_campaign_continues(tmp_path):
    from test_train_then_test import make
    c,a=make(tmp_path)
    call=a.call
    def skip_actor(role,payload,directory,public=None):
        if role=='actor' and Path(directory).is_relative_to(c.root/'test'):
            raise AgentAttemptsExhausted('fixture durable budget exhausted')
        return call(role,payload,directory,public)
    a.call=skip_actor
    c.run()
    summary=read(c.root/'test_summary.json')
    assert summary['tasks']==2 and summary['scores']['attempted']==2
    assert summary['scores']['attempt_status_counts']==dict(api_skipped=2)
    assert not list((c.root/'test/library/experiences').glob('*.json'))


def test_codex_requires_terminal_turn_and_regular_final_output(tmp_path):
    result=tmp_path/'result.txt';result.write_text('{"queries":["x"]}')
    log=tmp_path/'events';log.write_text(json.dumps(dict(type='turn.failed')))
    with pytest.raises(ValueError,match='terminal'):parse_final('codex',tmp_path,log)
    log.write_text(json.dumps(dict(type='turn.completed')))
    assert parse_final('codex',tmp_path,log)==dict(queries=['x'])
    result.unlink();result.symlink_to(log)
    with pytest.raises(ValueError,match='regular'):parse_final('codex',tmp_path,log)


def test_train100_is_fixed_prefix_and_keeps_excluded_out_of_test(tmp_path):
    from collections import Counter
    from three_d_rsi.rsi.train100 import build as build100, validate as validate100
    root = dataset(tmp_path)
    subset = build100(root)
    assert subset == build100(root)
    assert subset['partitions']['train'] == build(root)['partitions']['train'][:100]
    assert Counter(r['category'] for r in subset['partitions']['train']) == dict.fromkeys(['s1','s2','s3','s4','s5'],20)
    assert [r['number'] for r in subset['partitions']['train']] == [f'TR{i:03d}' for i in range(1,101)]
    assert subset['partitions']['train'][-1]['skill_number'] == 'S5-20'
    result = validate100(root, subset)
    assert (result['train'], result['excluded'], result['test'], result['hard_test']) == (100,161,739,132)
    train_ids = {r['id'] for r in subset['partitions']['train']}
    excluded = {r['id'] for r in subset['partitions']['excluded']}
    assert not train_ids & excluded and len(train_ids | excluded) == 261
    assert subset['train_attempts_including_initial'] == 3


@pytest.mark.parametrize('mutation', ['swap', 'replacement', 'skill_number', 'attempts', 'hard', 'index'])
def test_train100_rejects_protocol_drift(tmp_path, mutation):
    from three_d_rsi.rsi.train100 import build as build100, validate as validate100
    root = dataset(tmp_path); spec = build100(root)
    train = spec['partitions']['train']
    if mutation == 'swap': train[0], train[5] = train[5], train[0]
    elif mutation == 'replacement': train[0]['id'] = spec['partitions']['excluded'][0]['id']
    elif mutation == 'skill_number': train[0]['skill_number'] = 'S1-21'
    elif mutation == 'attempts': spec['train_attempts_including_initial'] = 4
    elif mutation == 'hard': train[0]['category'] = 'hardset'
    else:
        path = root/'metadata/all/test.jsonl'; path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError): validate100(root, spec)
