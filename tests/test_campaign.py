"""Behavioral checks for autonomous learning, evidence and interrupted recovery."""
import copy
import json
from pathlib import Path
import pytest
from test_rsi import RecordingAdapter, task, execute, score, skill
from three_d_rsi.rsi.campaign import Campaign, comparison, official_manifest
from three_d_rsi.rsi.runtime import Controller, settings
from three_d_rsi.rsi.store import digest, read, write_new
from three_d_rsi.rsi.registry import Registry


class Autonomous(RecordingAdapter):
    def __init__(self, stop=False):
        super().__init__()
        self.stop=stop

    def call(self, role, payload, directory, public=None):
        directory=Path(directory)
        if role not in {'manage','select'}:
            answer=super().call(role,payload,directory,public)
            if role=='evolver' and payload.get('autonomous'):
                answer['continue']=not self.stop
            return answer
        if (directory/'response.json').exists():return read(directory/'response.json')
        self.calls.append((role,copy.deepcopy(payload)))
        if role=='manage':
            node=skill('learned')
            node['evidence_refs']=list(payload['experiences'])
            answer=dict(action='update' if payload.get('learning_protocol')=='train_then_test' else 'validate',
                        proposal=dict(upsert_skills=[node]),reason='Use a reusable training lesson')
        else:
            answer=dict(decision='accept',reason='Fixture accepts independently measured evidence, not a numeric gate')
        write_new(directory/'response.json',answer)
        return answer


def manifest(item):return dict(schema_version='rsi-tasks-0.1',tasks=[item])


def test_evolver_can_stop_after_first_attempt(tmp_path):
    a=Autonomous(stop=True)
    c=Controller(tmp_path/'state',a,dict(autonomous_evolver=True),executor=execute,scorer=score)
    result=c.run(manifest(task(tmp_path)),'one')
    assert len(result['episodes'][0]['rounds'])==1
    assert sum(role=='actor' for role,_ in a.calls)==1


def test_three_attempts_includes_initial_and_four_rejected(tmp_path):
    with pytest.raises(ValueError,match='three attempts'):settings(dict(training_rounds_per_asset=4))
    a=Autonomous()
    c=Controller(tmp_path/'state',a,dict(autonomous_evolver=True),executor=execute,scorer=score)
    c.run(manifest(task(tmp_path)),'one')
    assert [p['round'] for r,p in a.calls if r=='actor']==[1,2,3]


def test_campaign_promotes_then_next_task_uses_new_bundle_and_resumes(tmp_path):
    train1=task(tmp_path,'a',family='a')
    train2=task(tmp_path,'b',family='b')
    dev=task(tmp_path,'d',split='dev',family='d')
    a=Autonomous(stop=True)
    c=Campaign(tmp_path/'campaign',a,dict(train=dict(schema_version='rsi-tasks-0.1',tasks=[train1,train2]),dev=manifest(dev)),
               {'fixture':'offline'},dict(max_role_calls=100,learning_protocol='paired_dev'),controller_kwargs=dict(executor=execute,scorer=score))
    result=c.run()
    assert result['status']=='complete'
    p=c.root/'train/runs'
    first=read(p/'task-0000/protocol.json')['initial_bundle']
    second=read(p/'task-0001/protocol.json')['initial_bundle']
    assert first!=second and 'learned' in c.registry.get(second)['skills']
    assert len(list((c.root/'train/registry/publications').glob('*.json')))==2
    count=len(a.calls)
    assert c.run()['bundle']==result['bundle'] and len(a.calls)==count
    assert not list((c.root/'dev').rglob('experiences/*.json'))


def test_publication_without_real_gate_fields_rejected(tmp_path):
    r=Registry(tmp_path);parent=r.initialize()
    candidate=copy.deepcopy(r.get());candidate['parent']=parent;key=r.put(candidate)
    with pytest.raises(ValueError,match='validation evidence'):r.publish(key,parent)


def test_new_campaign_cannot_import_unowned_skill_state(tmp_path):
    from three_d_rsi.rsi.store import atomic
    root=tmp_path/'campaign'
    registry=Registry(root/'train/registry');parent=registry.initialize()
    bundle=copy.deepcopy(registry.get());bundle['parent']=parent
    bundle['tools']['unowned_helper']=dict(code='def f(): return 1',dependencies=[])
    atomic(root/'train/registry/current.json',dict(bundle=registry.put(bundle)))
    with pytest.raises(ValueError,match='unowned learning state'):
        Campaign(root,Autonomous(),{},dict(fixture='offline'),controller_kwargs=dict(executor=execute,scorer=score))


def test_retryable_scoring_does_not_commit_experience(tmp_path):
    calls=[]
    def retry(gt,pred,out,config,frozen):
        assert not list((tmp_path/'state/library/experiences').glob('*.json'))
        calls.append(1);out.mkdir(exist_ok=True)
        (out/'retryable.json').write_text(json.dumps(dict(retryable=len(calls)==1)))
        return score(gt,pred,out,config,frozen)
    a=Autonomous(stop=True);c=Controller(tmp_path/'state',a,dict(autonomous_evolver=True),executor=execute,scorer=retry)
    m=manifest(task(tmp_path))
    c.run(m,'one')
    paid=sum(role=='actor' for role,_ in a.calls)
    c.run(m,'one')
    assert len(calls)==2
    assert sum(role=='actor' for role,_ in a.calls)==paid==1
    assert len(list((c.root/'library/experiences').glob('*.json')))==1


def test_offline_delay_does_not_consume_active_budget(tmp_path,monkeypatch):
    a=Autonomous(stop=True);c=Controller(tmp_path/'state',a,dict(autonomous_evolver=True,max_run_seconds=60),executor=execute,scorer=score)
    m=manifest(task(tmp_path));result=c.run(m,'one')
    import time
    now=time.time();monkeypatch.setattr('three_d_rsi.rsi.runtime.time.time',lambda:now+10000)
    assert c.run(m,'one')==result


def test_state_rejects_other_model(tmp_path):
    m=manifest(task(tmp_path))
    a=Autonomous(stop=True);a.model='a'
    Controller(tmp_path/'state',a,dict(autonomous_evolver=True),executor=execute,scorer=score).run(m,'a')
    b=Autonomous(stop=True);b.model='b'
    with pytest.raises(ValueError,match='State owner'):
        Controller(tmp_path/'state',b,dict(autonomous_evolver=True),executor=execute,scorer=score).run(m,'b')


def test_interrupted_execution_reuses_saved_actor(tmp_path):
    calls=[]
    def interrupted(code,public,out,**kwargs):
        calls.append(1)
        if len(calls)==1:
            out.mkdir();(out/'incomplete').write_text('partial')
            raise RuntimeError('simulated crash')
        return execute(code,public,out,**kwargs)
    a=Autonomous(stop=True);c=Controller(tmp_path/'state',a,dict(autonomous_evolver=True),executor=interrupted,scorer=score)
    m=manifest(task(tmp_path))
    with pytest.raises(RuntimeError,match='simulated crash'):c.run(m,'one')
    c.run(m,'one')
    assert len(calls)==2
    assert len(list((c.root/'runs/one').glob('episode_*/round_*/actor/response.json')))==1


def test_detail_fallback_only_when_gt_has_no_curvature():
    from three_d_rsi.geometry.detail_score import combine
    edge=dict(status='computed',thresholds=[dict(fscore=.7)])
    curve=dict(status='not_applicable',score=None,global_=[dict(gt_valid_anchors=0)])
    assert combine(edge,curve)['score']==.7
    curve['global_'][0]['gt_valid_anchors']=1
    assert combine(edge,curve)['score'] is None
    assert combine(edge,dict(status='not_requested'))['score'] is None


def test_campaign_reconciles_crash_after_publication(tmp_path,monkeypatch):
    a=Autonomous(stop=True)
    manifests=dict(train=manifest(task(tmp_path,'train')),dev=manifest(task(tmp_path,'dev',split='dev',family='dev')))
    c=Campaign(tmp_path/'campaign',a,manifests,{'fixture':'offline'},dict(max_role_calls=100,learning_protocol='paired_dev'),
               controller_kwargs=dict(executor=execute,scorer=score))
    original=c.registry.publish
    def lost(*args,**kwargs):
        original(*args,**kwargs)
        raise RuntimeError('crash after publication')
    monkeypatch.setattr(c.registry,'publish',lost)
    with pytest.raises(RuntimeError,match='crash after'):c.run()
    count=len(a.calls)
    monkeypatch.setattr(c.registry,'publish',original)
    c.run()
    assert len(a.calls)==count
    assert len(list((c.root/'train/registry/publications').glob('*.json')))==1


def test_official_test_cannot_be_relabeled_train(tmp_path,monkeypatch):
    import hashlib
    dataset=tmp_path/'dataset';(dataset/'metadata/all').mkdir(parents=True)
    hashes={}
    for split in ('train','test'):
        p=dataset/'metadata/all'/(split+'.jsonl');p.write_text(split)
        hashes[split]=hashlib.sha256(p.read_bytes()).hexdigest()
    t=task(tmp_path,'heldout',split='test')
    monkeypatch.setattr('three_d_rsi.rsi.cli.dataset_manifest',lambda *a,**kw:manifest(t))
    partition=dict(source_index_sha256=hashes,partitions=dict(train=[dict(id='heldout',family='family')],dev=[]))
    with pytest.raises(ValueError,match='official training partition'):official_manifest(dataset,partition)


def test_budget_cannot_reset_by_new_training_run(tmp_path):
    a=Autonomous(stop=True)
    c=Campaign(tmp_path/'campaign',a,dict(train=manifest(task(tmp_path,'train')),dev=manifest(task(tmp_path,'dev',split='dev',family='dev'))),
               {'fixture':'offline'},dict(max_role_calls=5,learning_protocol='paired_dev'),controller_kwargs=dict(executor=execute,scorer=score))
    for _ in range(2):
        with pytest.raises(RuntimeError,match='Campaign role-call budget'):c.run()
    assert len(list((c.root/'calls').glob('*.json')))==5


@pytest.mark.sandbox
def test_analysis_total_quota_and_parent_host_root_is_hidden(tmp_path):
    from three_d_rsi.rsi.analysis_sandbox import analyze
    result=analyze("""import pathlib,json
try:
    pathlib.Path('/proc/1/root/etc/passwd').read_text()
except OSError:
    pass
else:
    raise AssertionError('Supervisor host root exposed')
failed=False
try:
    for i in range(4):pathlib.Path('/work/'+str(i)).write_bytes(b'x'*(5*1024**2))
except OSError:
    failed=True
for p in pathlib.Path('/work').iterdir():p.unlink()
pathlib.Path('/work/result.json').write_text(json.dumps({'quota_enforced':failed}))
""",{},tmp_path/'analysis')
    assert result['receipt']['status']=='complete', (tmp_path/'analysis/analysis.log').read_text()
    assert result['result']==dict(quota_enforced=True)
    assert not (tmp_path/'analysis/0').exists()
