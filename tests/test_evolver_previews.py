import copy
from pathlib import Path
import pytest
from three_d_rsi.rsi.previews import validate_request
from three_d_rsi.rsi.runtime import Controller
from three_d_rsi.rsi.store import read,atomic
from test_rsi import task,RecordingAdapter,execute

LOCATION=dict(frame='gt_bbox_center_over_diagonal',center=[0,0,0],bbox_min=[-.1,-.1,-.1],bbox_max=[.1,.1,.1])
def scores(*args):
    return dict(status='computed',metrics={'surface_f1':.5},regional_feedback=[dict(region_id=i,area_weight=.5,surface_f1=.2,edge_f1=.3,curvature_score=.4,detail_score=.35,location=LOCATION) for i in [0,1]])

@pytest.mark.parametrize('ids',[[{}, {}, {}],[],[True],[{'region_id':99,'direction':[0,1,0]}],[{'region_id':0,'direction':[0,0,0]}],[{'region_id':0,'direction':[0,1,0],'zoom':3}]])
def test_preview_region_budget_is_enforced(ids):
    with pytest.raises(ValueError):validate_request(ids,scores())

@pytest.mark.parametrize('repeat',[False,True])
def test_controller_allows_only_one_inspection_request_per_round(tmp_path,monkeypatch,repeat):
    manifest=dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)])
    gt=tmp_path/'asset/private/gt.json';value=read(gt);value['geometry']={'diagonal_m':2.};atomic(gt,value)
    class Adapter(RecordingAdapter):
        def call(self,role,payload,directory,public=None):
            if role=='evolver':
                self.calls.append((role,copy.deepcopy(payload)))
                if 'inspection' not in payload or repeat:return {'inspect_views':[{'region_id':0,'direction':[0,-1,0]},{'region_id':0,'direction':[1,0,0]}]}
                assert public is not None
                assert 'public' not in payload['inspection']
                return {'feedback':'Diagnosis with code and images','lesson':'Transferable hypothesis'}
            return super().call(role,payload,directory,public)
    called=[]
    def render(*args):
        called.append(args[2]);public=tmp_path/'images';public.mkdir(exist_ok=True)
        return dict(status='computed',region_ids=args[2],seconds=.1,public=str(public))
    monkeypatch.setattr('three_d_rsi.rsi.runtime.render_previews',render)
    adapter=Adapter();controller=Controller(tmp_path/'state',adapter,dict(training_rounds_per_asset=1),executor=execute,scorer=scores)
    if repeat:
        from three_d_rsi.rsi.reliability import ResponseRetriesExhausted
        with pytest.raises(ResponseRetriesExhausted,match='evolver response format rejected'):controller.run(manifest,'check')
    else:
        result=controller.run(manifest,'check');count=len(adapter.calls)
        assert controller.run(manifest,'check')==result and len(adapter.calls)==count
    assert len(called)==1 and len(called[0])==2 and all(v['region_id']==0 for v in called[0])

def test_evolver_receives_one_prior_attempt_and_test_never_previews(tmp_path,monkeypatch):
    monkeypatch.setattr('three_d_rsi.rsi.runtime.render_previews',lambda *a:pytest.fail('Unexpected inspection'))
    adapter=RecordingAdapter();c=Controller(tmp_path/'state',adapter,executor=execute,scorer=scores)
    c.run(dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)]),'train')
    payloads=[p for role,p in adapter.calls if role=='evolver']
    assert payloads[0]['prior_attempts']==[]
    for i,p in enumerate(payloads[1:],1):
        assert len(p['prior_attempts'])==1 and p['prior_attempts'][0]['round']==i
        assert p['prior_attempts'][0]['scores']['metrics']['surface_f1']==.5
    before=len(payloads)
    heldout=task(tmp_path,'heldout','test','other');(Path(heldout['gt'])/'gt.npz').write_bytes(b'different heldout geometry')
    c.run(dict(schema_version='rsi-tasks-0.1',tasks=[heldout]),'test')
    assert sum(role=='evolver' for role,p in adapter.calls)==before
