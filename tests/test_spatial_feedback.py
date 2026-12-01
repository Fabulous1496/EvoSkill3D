import copy
import numpy as np
import pytest
from three_d_rsi.numeric_evaluator import region_bounds,region_span,region_location
from three_d_rsi.metrics import clean_location,public_report,FEEDBACK_SCHEMA
from three_d_rsi.rsi.boundaries import feedback

def test_region_location_uses_clipped_triangle_not_parent_triangle():
    arrays=dict(vertices_m=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,2.]]),triangles=np.array([[0,1,2]]),
        face_region=np.array([-1]),fragment_region=np.array([0]),fragment_face=np.array([0]),
        fragment_barycentric=np.array([[[1.,0.,0.],[.5,.5,0.],[.5,0.,.5]]]))
    bounds=region_bounds(arrays,0)
    np.testing.assert_allclose(bounds,[[0,0,0],[1,1,1]])
    assert region_span(arrays,0)==pytest.approx(3**.5)
    location=region_location(bounds,np.ones(3),12**.5)
    np.testing.assert_allclose(location['bbox_max'],[0,0,0])
    np.testing.assert_allclose(location['center'],[-.5/12**.5]*3)
    shifted=copy.deepcopy(arrays);offset=np.array([17.,-4.,8.]);shifted['vertices_m']=arrays['vertices_m']*3+offset
    transformed=region_location(region_bounds(shifted,0),np.ones(3)*3+offset,3*12**.5)
    for key in ['center','bbox_min','bbox_max']:np.testing.assert_allclose(transformed[key],location[key])
    assert region_location(region_bounds(arrays,99),np.ones(3),12**.5) is None

def test_feedback_allows_only_normalized_location_and_preserves_scores():
    location=dict(frame='gt_bbox_center_over_diagonal',center=[0.,0.,.25],bbox_min=[-.1,-.1,.2],bbox_max=[.1,.1,.3],secret_mesh='PRIVATE')
    raw=dict(status='computed',metrics={'surface_f1':.7},regional_feedback=[dict(region_id=2,area_weight=1.,surface_f1=.6,edge_f1=.4,curvature_score=.9,detail_score=.6,location=location,vertices='PRIVATE')])
    result=feedback(raw)
    assert result['feedback_schema']==FEEDBACK_SCHEMA
    assert result['metrics']['surface_f1']==.7
    assert result['regional_feedback'][0]['location']['center']==[0.,0.,.25]
    assert 'PRIVATE' not in str(result)
    bad=copy.deepcopy(location);bad['center'][0]=float('nan');assert clean_location(bad) is None
    bad=copy.deepcopy(location);bad['bbox_max'][0]=4.;assert clean_location(bad) is None
    bad=copy.deepcopy(location);bad['center'][0]=.1;assert clean_location(bad) is None

def test_resume_rejects_old_feedback_contract(tmp_path):
    from test_rsi import task,RecordingAdapter,execute,score
    from three_d_rsi.rsi.runtime import Controller
    from three_d_rsi.rsi.store import read,atomic
    c=Controller(tmp_path/'state',RecordingAdapter(),executor=execute,scorer=score)
    manifest=dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)])
    c.run(manifest,'train')
    path=tmp_path/'state/runs/train/protocol.json';data=read(path)
    data['protocol'].pop('feedback_schema');atomic(path,data)
    with pytest.raises(ValueError,match='Frozen run configuration changed'):c.run(manifest,'train')
