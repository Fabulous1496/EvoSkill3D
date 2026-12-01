import pytest
from three_d_rsi.metrics import NAMES,public_report,aggregate,FEEDBACK_SCHEMA
from three_d_rsi.rsi.boundaries import feedback,INSTRUCTION
from three_d_rsi.rsi.runtime import DEFAULTS

def test_six_scalars_and_low_coverage_not_failure():
    raw=dict(status='partial',protocol='v',geometry=dict(surface={'global_':{'f1':.4,'normalized_chamfer':.02}},
        detail={'combined':{'score':.3}},dimensions={'axes':[{'absolute_relative_error':x} for x in [.1,.2,.3]]}),
        semantic={'uni3d':{'status':'computed','score':.8},'dinov2':{'status':'computed','score':.7},'siglip2':{'score':.9}},
        requested_semantics=['uni3d','dinov2'])
    result=public_report(raw)
    assert set(result['metrics'])==set(NAMES) and len(NAMES)==6
    assert result['status']=='computed' and result['metrics']['scale_error']==pytest.approx(.2)
    assert 'structure_error' not in result['metrics']
    assert feedback(result)==dict(status='computed',feedback_schema=FEEDBACK_SCHEMA,metrics=result['metrics'],auxiliary_metrics={'local_surface_f1':None},regional_feedback=[])
    assert DEFAULTS['semantics']==['uni3d','dinov2']
    assert 'Blender 5.0' in INSTRUCTION and 'Do not render' in INSTRUCTION

def test_fail_and_na_do_not_disappear_from_denominator():
    good=dict(status='computed',protocol='v',metrics=dict(surface_f1=.8),applicability=dict(surface_f1=True,detail_score=False))
    bad=dict(status='fail',protocol='v',metrics={},applicability=dict(surface_f1=True,detail_score=False))
    summary=aggregate([good,bad]);s=summary['metrics']['surface_f1']
    assert s['attempted']==2 and s['count']==1 and s['applicable_valid_rate']==.5
    assert summary['metrics']['detail_score']['not_applicable']==2
    assert set(summary['metrics'])==set(NAMES)


def test_default_six_protocol_disables_structural_matching():
    from three_d_rsi.numeric_evaluator import default_config
    cfg=default_config({'schema_version':'rsi-gt-1.1'})
    assert cfg['schema_version']=='numeric-six-1.2'
    assert 'score_relative_structure' not in cfg

def test_local_f1_uses_gt_area_and_keeps_missing_prediction_region():
    from three_d_rsi.metrics import local_surface_f1
    raw={'geometry':{'surface':{'regions':[{'gt_area_fraction':.25,'f1':.8},{'gt_area_fraction':.75,'f1':0.}]}}}
    assert local_surface_f1(raw)==pytest.approx(.2)
    report=public_report({'status':'computed',**raw,'applicability':{'surface':True}})
    assert len(report['metrics'])==6
    assert report['auxiliary_metrics']['local_surface_f1']==pytest.approx(.2)
    result=aggregate([report,public_report({'status':'fail','applicability':{'surface':True}})])
    assert len(result['metrics'])==6
    assert result['auxiliary_metrics']['local_surface_f1']['applicable_valid_rate']==.5
    raw['geometry']['surface']['regions'][1]['f1']=None
    assert local_surface_f1(raw) is None
