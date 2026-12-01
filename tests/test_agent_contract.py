import json
from pathlib import Path
import pytest
from three_d_rsi.rsi.agent_contract import normalize,parse_object
from three_d_rsi.rsi.reliability import validate_response,ResponseFormatError
from three_d_rsi.rsi.official_agent import OfficialAgentAdapter,AgentAttemptsExhausted
from three_d_rsi.rsi.store import read,write_new
from three_d_rsi.rsi.source_epoch import migrate


def adapter(monkeypatch):
    monkeypatch.setattr('three_d_rsi.rsi.official_agent.binary_identity',lambda _:dict(version='fixture',sha256='fixture'))
    return OfficialAgentAdapter(engine='codex',binary='/usr/bin/false',base_url='https://api.example.invalid/v1',model='fixed',api_key='unused-fixture',rsi=True)


def test_actor_metadata_is_compatible_but_python_is_unchanged():
    code='import bpy\nx = 1\n';answer,changes=normalize('actor',{},dict(code=code,comment='extra metadata'))
    assert answer==dict(code=code,used_skills=[],summary='') and changes
    validate_response('actor',{},answer)
    answer,_=normalize('actor',{},dict(python_code='```python\n'+code+'```'))
    assert answer['code']==code
    with pytest.raises(ResponseFormatError):normalize('actor',{},dict(code=code,script='x=2'))


def test_substantive_actor_and_evolver_requirements_still_enforced():
    answer,_=normalize('actor',{},dict(code='x=1',used_skills=['invented']))
    with pytest.raises(ResponseFormatError):validate_response('actor',{},answer)
    answer,_=normalize('evolver',dict(autonomous=True),dict(feedback='observed',lesson='lesson',extra='metadata'))
    with pytest.raises(ResponseFormatError):validate_response('evolver',dict(autonomous=True),answer)
    answer,_=normalize('evolver',dict(autonomous=True),dict(feedback='observed',lesson='lesson',continue_='true'))
    with pytest.raises(ResponseFormatError):validate_response('evolver',dict(autonomous=True),answer)


def test_fenced_json_and_extra_evolver_metadata_are_lossless():
    assert parse_object('Result:\n```json\n{"queries":"shape"}\n```')==dict(queries='shape')
    assert parse_object(json.dumps('{"queries":["shape"]}'))==dict(queries=['shape'])
    raw={'feedback':'observed','lesson':'lesson','continue':'false','queries':'geometry','confidence':0.8}
    answer,_=normalize('evolver',dict(autonomous=True),raw)
    assert answer=={'feedback':'observed','lesson':'lesson','continue':False,'queries':['geometry']}
    validate_response('evolver',dict(autonomous=True),answer)
    for text in ['{"a":1}{"a":2}','```json\n{}\n```\n{"x":2}','```json\n{\n```']:
        with pytest.raises(ResponseFormatError):parse_object(text)


@pytest.mark.parametrize('role',['actor','evolver','manage'])
def test_all_learning_roles_use_the_official_session_and_correct_prompt(tmp_path,monkeypatch,role):
    a=adapter(monkeypatch);seen=[]
    payload=dict(learning_protocol='train_then_test',autonomous=True)
    responses={'actor':dict(code='x=1'), 'evolver':{'feedback':'f','lesson':'l','continue':False},'manage':dict(action='update',proposal={},reason='training lesson')}
    def session(system,supplied,folder,public):seen.append(system);return responses[role]
    monkeypatch.setattr(a,'_session',session)
    result=a.call(role,payload,tmp_path/role)
    assert len(seen)==1 and read(tmp_path/role/'agent_attempts/00/raw_final.json')==responses[role]
    if role=='manage':assert '"action":"update"' in seen[0] and '"action":"validate"' not in seen[0]
    assert (tmp_path/role/'agent_attempts/00/normalization.json').exists()


def test_format_retry_receives_specific_feedback_and_keeps_six_attempt_budget(tmp_path,monkeypatch):
    a=adapter(monkeypatch);seen=[]
    def session(system,payload,folder,public):
        seen.append(payload)
        return dict(action='validate',proposal={},reason='candidate') if len(seen)==1 else dict(action='update',proposal={},reason='train adoption')
    monkeypatch.setattr(a,'_session',session)
    assert a.call('manage',dict(learning_protocol='train_then_test'),tmp_path)['action']=='update'
    assert 'Use update' in seen[1]['harness_format_feedback']['error']
    assert read(tmp_path/'agent_session_budget.json')['used']==2
    assert read(tmp_path/'agent_attempts/00/raw_final.json')['action']=='validate'


def test_source_epoch_is_explicit_preserves_evidence_and_is_idempotent(tmp_path):
    old=dict(source='old',mode='learn',profile={'model':'fixed'},authority={'train':150})
    write_new(tmp_path/'experiment.json',old);write_new(tmp_path/'identity.json',dict(source='old',adapter='fixed'))
    write_new(tmp_path/'score.json',dict(value=0.4));write_new(tmp_path/'agent_session_budget.json',dict(used=6))
    migrate(tmp_path,'old',dict(old,source='new'));migrate(tmp_path,'old',dict(old,source='new'))
    assert read(tmp_path/'source_epochs/old-new/experiment.json')==old
    assert read(tmp_path/'score.json')==dict(value=0.4) and read(tmp_path/'agent_session_budget.json')==dict(used=6)
    with pytest.raises(ValueError):migrate(tmp_path,'new',dict(old,source='other',profile={'model':'different'}))


def test_source_continuation_cannot_shrink_training_partition(tmp_path):
    old = dict(source='old', protocol='official-agent-150-v1', mode='learn',
               authority={'partition': 'train150-digest'}, profile={'model': 'fixed'})
    write_new(tmp_path/'experiment.json', old)
    write_new(tmp_path/'identity.json', dict(source='old', adapter='fixed'))
    new = dict(old, source='new', protocol='official-agent-100-v1',
               authority={'partition': 'train100-digest'})
    with pytest.raises(ValueError, match='Continuation cannot change'):
        migrate(tmp_path, 'old', new)
    assert read(tmp_path/'experiment.json') == old
    assert not (tmp_path/'source_epochs').exists()
