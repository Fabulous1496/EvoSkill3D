import copy
import pytest
from three_d_rsi.rsi.harness import limits,fit_management,inspect_bundle
from three_d_rsi.rsi.registry import seed_bundle
from three_d_rsi.rsi.runtime import settings
from three_d_rsi.rsi.store import encoded,read,write_new
from three_d_rsi.rsi.access import visible_bundle
from test_campaign import Autonomous,manifest
from test_rsi import task,execute,score
from three_d_rsi.rsi.campaign import Campaign,PauseRequested

def payload(bundle=None):
    return dict(bundle=bundle or seed_bundle(),experiences={str(i):dict(code_excerpt='中'*4000,lesson='x'*4000,feedback='y'*2000,metrics={'surface_f1':.5},status='computed') for i in range(3)},tool_result=None,harness_limits=limits(settings({}),'manage'),budget={},available_rollback_versions=[])

def test_multibyte_management_fits_without_mutating_evidence():
    data=payload();original=copy.deepcopy(data)
    result=fit_management(data,48000)
    assert len(encoded(result))<=48000 and result['experiences']
    assert result['context_view']['payload_utf8_bytes']==len(encoded(result))
    assert data==original
    assert result['context_view']['experience_previews_shortened']

def test_large_library_is_paged_and_full_node_is_recoverable():
    bundle=seed_bundle()
    for i in range(100):bundle['tools'][f'tool_{i:03d}']=dict(code='x=1\n'*5000,dependencies=[])
    result=fit_management(payload(bundle),48000)
    assert len(encoded(result))<=48000 and result['context_view']['partial']
    assert result['context_view']['counts']['tools']==len(bundle['tools'])
    offset=0;parts=[]
    while offset is not None:
        page=inspect_bundle(bundle,dict(node_id='tool_099',offset=offset));parts.append(page['json_chunk']);offset=page['next_offset']
    assert ''.join(parts)==encoded(bundle['tools']['tool_099']).decode()
    assert 'tool_099' in inspect_bundle(bundle,dict(section='tools',query='099'))['node_ids']

def test_inspection_cannot_read_disabled_node():
    bundle=seed_bundle();bundle['tools']['hidden']=dict(code='x=1',dependencies=[])
    view,_=visible_bundle(bundle,dict(disabled_nodes=['hidden']))
    with pytest.raises(ValueError,match='blocked'):inspect_bundle(view,dict(node_id='hidden'))

def test_live_limits_match_execution_and_retry_settings():
    cfg=settings(dict(actor_timeout_seconds=7200,sandbox_memory_gb=64))
    info=limits(cfg,'actor',128000)
    assert info['execution']['cpu_seconds']==7200 and info['execution']['memory_gib']==64
    assert info['output']['api_max_output_tokens']==128000
    assert info['management']['payload_utf8_bytes']==48000

def test_existing_management_payload_reused_before_new_context_size_check(tmp_path):
    a=Autonomous(stop=True)
    c=Campaign(tmp_path/'campaign',a,dict(train=manifest(task(tmp_path,'train')),test=manifest(task(tmp_path,'test',split='test',family='test'))),{},dict(max_role_calls=100),controller_kwargs=dict(executor=execute,scorer=score))
    folder=c.root/'steps/0000';request=folder/'training-decisions/decision-0000'
    from three_d_rsi.rsi.store import digest
    bundle=c.registry.get();parent=digest(bundle)
    saved=payload(bundle);saved['experiences']={};saved['learning_protocol']='train_then_test'
    write_new(request/'payload.json',saved)
    write_new(request/'response.json',dict(action='wait',reason='existing decision'))
    c.config['max_context_chars']=10
    c.manage(folder,parent,[],0)
    assert read(request/'payload.json')==saved

def test_new_roles_receive_limits_and_completed_resume_makes_no_calls(tmp_path):
    a=Autonomous(stop=True)
    c=Campaign(tmp_path/'campaign',a,dict(train=manifest(task(tmp_path,'train')),test=manifest(task(tmp_path,'test',split='test',family='test'))),{},dict(max_role_calls=100),controller_kwargs=dict(executor=execute,scorer=score))
    c.run()
    assert all('harness_limits' in p for role,p in a.calls if role in ('plan','actor','evolver','manage'))
    count=len(a.calls);c.run();assert len(a.calls)==count
