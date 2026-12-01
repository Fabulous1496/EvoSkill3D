"""Release compatibility, missing-reference semantics and compact ZIP preservation."""
import importlib.util
import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
from three_d_rsi.common import PROJECT
from three_d_rsi.gt.release import ARRAYS, SCHEMA, validate
from three_d_rsi.gt.reader import load
from three_d_rsi.numeric_evaluator import default_config, aggregate_six


def minimal():
    a={k:np.zeros(1) for k in ARRAYS}
    a.update(vertices_m=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),triangles=np.array([[0,1,2]]),
             sample_xyz=np.array([[.2,.2,0.]]),sample_normal=np.array([[0.,0.,1.]]),sample_weight=np.ones(1),sample_region=np.zeros(1,dtype=int),
             face_entity=np.array([-1]),entity_centroids_m=np.empty((0,3)),relation_pairs=np.empty((0,2),int),
             curvature_sample_indices=np.array([0],dtype=np.int64),curvature_radii_m=np.array([.005,.01,.02]),
             curvature_values=np.full((1,3,2),np.nan),curvature_valid=np.zeros((1,3),bool),
             feature_uni3d=np.ones(4),feature_siglip2=np.ones((1,4)),feature_dinov2=np.ones((1,4)))
    g=dict(schema_version=SCHEMA,unit='m',protocol={'surface_samples':1},entities={'count':0,'relation_status':'unavailable_reference_entities'},features={x:{'camera_ids':['c0']} for x in ['siglip2','dinov2']})
    from three_d_rsi.geometry.curvature import PROTOCOL
    g["protocol"].update(PROTOCOL)
    return g,a


def test_release_reader_without_audit_fields(tmp_path):
    g,a=minimal();(tmp_path/'gt.json').write_text(json.dumps(g));np.savez_compressed(tmp_path/'gt.npz',**a)
    gg,aa=load(tmp_path);assert gg==g;assert set(aa)==ARRAYS


@pytest.mark.parametrize('mutation',['nan_mesh','bad_face','missing_array','zero_feature','wrong_views'])
def test_release_rejects_invalid_arrays(mutation):
    g,a=minimal()
    if mutation=='nan_mesh':a['vertices_m'][0,0]=np.nan
    if mutation=='bad_face':a['triangles'][0,0]=100
    if mutation=='missing_array':del a['sample_weight']
    if mutation=='zero_feature':a['feature_uni3d']*=0
    if mutation=='wrong_views':g['features']['siglip2']['camera_ids']=[]
    with pytest.raises(ValueError):validate(g,a)


def test_release_budget_and_metric_specific_aggregation():
    assert default_config({'schema_version':SCHEMA})['schema_version']=='numeric-six-1.2'
    with pytest.raises(ValueError):default_config({'schema_version':'rsi-gt-1.0'})
    with pytest.raises(ValueError):default_config({})
    result=aggregate_six([{'status':'computed','semantic':{'uni3d':{'status':'computed','score':.75},'dinov2':{'status':'missing_dependency'}}}, {'status':'invalid_prediction'}])
    assert result['metrics']['uni3d']['mean']==.75
    assert result['metrics']['uni3d']['count']==1
    assert result['metrics']['dinov2']['mean'] is None
    assert result['metrics']['dinov2']['count']==0



def test_release_cli_records_failed_prediction(tmp_path, monkeypatch):
    from three_d_rsi import release_cli
    g,a=minimal();monkeypatch.setattr(release_cli,'load',lambda _: (g,a))
    result=release_cli.evaluate_mesh(tmp_path/'private',tmp_path/'absent.npz',None,[], 'cpu',tmp_path/'score.json')
    assert result['status']=='fail'
    assert json.loads((tmp_path/'score.diagnostics.json').read_text())['error']['type']=='FileNotFoundError'
    assert result['applicability']['detail_score'] is True  # GT edges remain applicable without curvature.
    assert result['evaluation_seconds']>0 and (tmp_path/'score.json').exists()


def test_curvature_version_requires_matching_protocol():
    from three_d_rsi.geometry.curvature import PROTOCOL
    g,a=minimal();g['protocol'].pop('curvature_algorithm')
    with pytest.raises(ValueError):validate(g,a)
    g['protocol'].update(PROTOCOL);assert validate(g,a)
    assert default_config(g)['schema_version']=='numeric-six-1.2'
    g['protocol']['curvature_support_samples']=100000
    with pytest.raises(ValueError):validate(g,a)


def test_aggregate_rejects_cross_protocol_scores():
    with pytest.raises(ValueError):
        aggregate_six([dict(protocol='numeric-seven-1.0'),dict(protocol='numeric-seven-1.1')])


def test_evaluator_rejects_mismatched_gt_protocol():
    from three_d_rsi.numeric_evaluator import evaluate_arrays
    with pytest.raises(ValueError,match='protocol does not match'):
        evaluate_arrays({'schema_version':'rsi-gt-1.1'},{},None,None,{'schema_version':'numeric-seven-1.0'})
