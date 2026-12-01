"""Deterministic synthetic orchestration fixture; no native tools or paid calls."""
from pathlib import Path
import os,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/three_d_rsi/rsi/batch_deployment'))
import boot
from PIL import Image
boot.REPORT=Path.cwd()/'reports'
boot.STATE=Path.cwd()/'fresh-state'
os.environ['SLURM_JOB_ID']='synthetic-fixture'
synthetic_manifest={}
for split,n in [('train',5),('test',2)]:
    tasks=[]
    for i in range(n):
        root=Path.cwd()/'data'/split/str(i)
        public=root/'public';private=root/'private'
        public.mkdir(parents=True);private.mkdir()
        Image.new('RGB',(64,64),'red').save(public/'red.png')
        (public/'cameras.json').write_text(json.dumps(dict(cameras=[dict(image='red.png')])))
        (private/'gt.json').write_text(json.dumps(dict(schema_version='rsi-gt-1.1')))
        (private/'gt.npz').write_bytes((split+str(i)).encode())
        tasks.append(dict(task_id=split+'-'+str(i),family=split+'-'+str(i),split=split,public=str(public),gt=str(private)))
    synthetic_manifest[split]=dict(schema_version='rsi-tasks-0.1',tasks=tasks)
"""Slurm-only behavioral fixtures and actual official native dsh local-server test."""
import boot
import copy
import hashlib
import http.server
import json
import os
from pathlib import Path
import threading
import time
from PIL import Image
from three_d_rsi.rsi.store import read, write_new, atomic, digest
from three_d_rsi.rsi.registry import seed_bundle
from three_d_rsi.rsi.reliability import ResponseFormatError
from three_d_rsi.rsi.official_agent import AgentAttemptsExhausted
from workflow import Workflow
from memory import bounded_bundle, context, neighbors
from native import BatchAdapter, VIEW, validate, accept_receipts

CHECKS=[]
def checked(name,condition=True):
    assert condition,name
    CHECKS.append(name)

def rejects(name,fn):
    try: fn()
    except (ValueError,ResponseFormatError): checked(name)
    else: raise AssertionError(name)

JOB=os.environ['SLURM_JOB_ID']
OUT=boot.REPORT/('validation-'+JOB);OUT.mkdir(parents=True,exist_ok=False)
manifest=synthetic_manifest
small={k:dict(schema_version='rsi-tasks-0.1',tasks=v['tasks'][:5 if k=='train' else 2]) for k,v in manifest.items()}
paid_before=list((boot.STATE/'train/runs').glob('*/allocation.json'))
checked('new experiment has no imported attempts',not paid_before and not (boot.STATE/'identity.json').exists())


def executor(code,public,out,**kwargs):
    out.mkdir(parents=True,exist_ok=True);(out/'prediction.blend').write_bytes(b'FIXTURE-NOT-A-BLEND')
    return dict(status='complete',seconds=0)

def scorer(*args,**kwargs): return dict(status='fail')


class Fixture:
    harness_identity={'fixture':'batch-behavior-not-real-inference'}
    fixture={'kind':'deterministic orchestration'}
    stop_requested=False
    def __init__(self): self.calls=[];self.fail_actor=False;self.fail_review=False;self.seen=[]
    def call(self,role,payload,directory,public=None):
        path=Path(directory)/'response.json'
        if path.exists(): return read(path)
        if self.fail_actor: raise AgentAttemptsExhausted('fixture exhausted six sessions')
        self.calls.append((role,str(directory)));self.seen.append(payload)
        answer=dict(code='print("behavioral fixture")\n',used_skills=[],summary='')
        write_new(path,answer);return answer
    def batch_call(self,payload,directory,bundle,source,callback=None):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        path=directory/'response.json'
        if path.exists(): return read(path)
        if self.fail_review and payload['stage']=='review': raise AgentAttemptsExhausted('fixture Evolver unavailable')
        self.calls.append((payload['stage'],str(directory)));self.seen.append(payload)
        if payload['stage']=='retrieve':
            ids=[k for k in ('fixture_a','fixture_b') if k in bundle['skills']]
            answer=dict(action='wait',reason='fixture',seeds=ids[:1],queries=ids,
                graph_paths=[ids] if len(ids)>1 else [],guidance='Apply only if relevant')
        else:
            phase=payload['phase']
            answer=dict(action='wait',reason='fixture synthetic feedback',summary='Compact fixture lesson',
                retry=[] if phase==2 else [dict(task='item-01',feedback='Improve geometry'),dict(task='item-02',feedback='Improve placement')])
            if phase<2 and payload['allowed_evidence_refs']:
                refs=payload['allowed_evidence_refs'][:1]
                nodes=[dict(skill_id='fixture_'+key,home_library='S1',parent_id='S1',kind='skill',
                    title='Fixture '+key,method='Preserve dimensions',conditions='Fixture'+str(phase),
                    counterexamples='No claimed real improvement',code='',dependencies=[],evidence_refs=refs) for key in ('a','b')]
                answer.update(action='update',proposal=dict(upsert_skills=nodes,edges=[dict(
                    endpoints=['fixture_a','fixture_b'],weight=.8,provenance_refs=refs)]))
        token=VIEW.set((bundle,callback))
        try: validate('manage',payload,answer)
        finally: VIEW.reset(token)
        write_new(path,answer);return answer


fixture=Fixture();state=OUT/'behavior'
runner=Workflow(state,fixture,small,executor=executor,scorer=scorer,production=False)
# Simulate process loss after the pointer changes, before review complete receipt.
original_publish=runner.registry.publish
lost=[False]
def interrupted(*a,**kw):
    original_publish(*a,**kw)
    if not lost[0]: lost[0]=True;raise RuntimeError('fixture power loss after publish')
runner.registry.publish=interrupted
try: runner.run()
except RuntimeError as exc: assert str(exc)=='fixture power loss after publish'
else: raise AssertionError('interruption not injected')
calls_after_initial=len(fixture.calls)
runner.registry.publish=original_publish
runner.run()
checked('publication recovery does not repeat initial five Actors',sum(r=='actor' for r,_ in fixture.calls)==11)
checked('two selected tasks get exactly three attempts',runner.used(0)==runner.used(1)==3)
checked('other three tasks get one attempt',all(runner.used(i)==1 for i in (2,3,4)))
checked('three batch reviews, no per-task Evolver',sum(r=='review' for r,_ in fixture.calls)==3)
checked('every Actor attempt has Evolver retrieval',sum(r=='retrieve' for r,_ in fixture.calls)==11)
checked('fresh library initial export',read(state/'exports/B_pre.json')==seed_bundle())
checked('train finishes before test freeze',(state/'training_complete.json').exists())
checked('test has no experiences and unchanged final library',not list((state/'test/library/experiences').glob('*.json')) and digest(runner.registry.get())==digest(read(state/'exports/B_post.json')))
checked('retrieval never sees Test scores',all('experiences' not in p and 'scores' not in p for p in fixture.seen if p.get('read_only')))
calls=len(fixture.calls);runner.run()
checked('full restart reuses cached work and decisions',len(fixture.calls)==calls)
checked('real graph paths retained',any(read(p)['graph_paths'] for p in (state/'train/runs').glob('*/episode_0000/retrieval.json')))
checked('graph two-hop expansion',set(neighbors(runner.registry.get(),['fixture_a']))=={'fixture_a','fixture_b'})
checked('raw experiences contain no fabricated per-task lessons',all(read(p)['lesson']=='' for p in (state/'train/library/experiences').glob('*.json')))
checked('batch summaries bounded',all(len(read(p)['summary'])<=2400 for p in (state/'batches').glob('*/complete.json')))

empty=Fixture();empty.fail_actor=True;empty.fail_review=True
skipped=Workflow(OUT/'skipped',empty,small,executor=executor,scorer=scorer,production=False)
skipped.run()
checked('all API failures do not stop later tasks/Test',(skipped.root/'test_summary.json').exists())
checked('failed API attempts never fabricate skill evidence',not list((skipped.root/'train/library/experiences').glob('*.json')))

bundle=runner.registry.get()
bad_payload=dict(stage='review',attempts={'item-01':3},retry_targets=['item-01'],final=False)
token=VIEW.set((bundle,lambda x:None))
rejects('fourth attempt rejected',lambda:validate('manage',bad_payload,dict(action='wait',reason='x',summary='x',retry=[dict(task='item-01',feedback='x')])))
bad_payload.update(attempts={'item-01':1,'item-02':1})
rejects('new target after initial selection rejected',lambda:validate('manage',bad_payload,dict(action='wait',reason='x',summary='x',retry=[dict(task='item-02',feedback='x')])))
rejects('false Graph path rejected',lambda:validate('manage',dict(stage='retrieve'),dict(action='wait',reason='x',guidance='x',queries=[],seeds=[],graph_paths=[['S1','S2']])) )
VIEW.reset(token)
huge=copy.deepcopy(bundle)
for i in range(4):
    node=copy.deepcopy(huge['skills']['fixture_a']);node.update(skill_id='big_'+str(i),code='#'+'x'*90000+'\n')
    huge['skills'][node['skill_id']]=node
rejects('oversize active Library rejected without truncating code',lambda:bounded_bundle(huge))
rejects('oversize selected dependency closure rejected',lambda:context(huge,['big_'+str(i) for i in range(4)]))
valid=dict(http_status=200,terminal=True,identity_verified=True,returned_models=[boot.MODEL],stop_reasons=['end_turn'])
checked('recovered HTTP400 plus complete final accepted',accept_receipts([dict(http_status=400,terminal=False,returned_models=[]),valid])['recovered_requests']==1)
rejects('truncated final rejected',lambda:accept_receipts([dict(valid,terminal=False)]))
rejects('foreign model anywhere rejected',lambda:accept_receipts([dict(valid,returned_models=['other']),valid]))

# Scoring interruption must reuse a paid Actor output, not open a new modeling
# attempt or reset its generation budget on restart.
flaky=Fixture();remaining=[True]
def intermittent_scorer(*args,**kwargs):
    if remaining[0]:
        remaining[0]=False
        raise KeyboardInterrupt('fixture scoring allocation interrupted')
    return scorer(*args,**kwargs)
recovered=Workflow(OUT/'scorer-recovery',flaky,small,executor=executor,
    scorer=intermittent_scorer,production=False)
try: recovered.run()
except KeyboardInterrupt as exc: assert 'fixture scoring allocation interrupted' in str(exc)
else: raise AssertionError('Scoring interruption not injected')
recovered.run()
checked('scoring interruption reuses code and preserves modeling attempts',sum(r=='actor' for r,_ in flaky.calls)==11 and recovered.used(0)==3)
special=copy.deepcopy(bundle)
special['skills']['fixture_b']['parent_id']='fixture_a'
special['skills']['fixture_a']['dependencies']=['fixture_b']
# Tree ancestry must not reverse the separate code dependency ordering.
ctx=context(special,['fixture_b'])
checked('code dependency topology stays distinct from Tree parent order',ctx['execution_order'].index('fixture_b')<ctx['execution_order'].index('fixture_a'))


# Persistent scorer failure must skip locally, not launch another paid Actor or
# an evidence-free Evolver review; later tasks and frozen Test still finish.
import functools
import three_d_rsi.rsi.stage_recovery as recovery
original_scoring=recovery.scoring
recovery.scoring=functools.partial(original_scoring,sleep=lambda _:None)
infrastructure=Fixture();score_calls=[]
def broken_scorer(*args,**kwargs):
    score_calls.append(1)
    raise RuntimeError('Retryable scoring infrastructure failure; permanent fixture')
try:
    robust=Workflow(OUT/'infrastructure-skip',infrastructure,small,executor=executor,
        scorer=broken_scorer,production=False)
    robust.run()
    checked('permanent local failures skip and finish Train/Test',
        (robust.root/'test_summary.json').exists() and len(score_calls)==21)
    checked('scoring skips never regenerate or invoke evidence-free reviews',
        sum(r=='actor' for r,_ in infrastructure.calls)==7 and
        not any(r=='review' for r,_ in infrastructure.calls) and
        not list((robust.root/'train/library/experiences').glob('*.json')))
    billed=len(infrastructure.calls);robust.run()
    checked('exhausted local skips survive complete resume without API',
        len(infrastructure.calls)==billed and len(score_calls)==21 and
        all(read(p).get('status')=='infrastructure_skipped' for p in robust.root.glob('*/runs/*/episode_0000/episode.json')))
finally: recovery.scoring=original_scoring


print(json.dumps(dict(status='passed',checks=CHECKS,count=len(CHECKS),paid_api_calls=0)))
