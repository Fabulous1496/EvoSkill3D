from pathlib import Path
"""Analytic controls for the new numeric protocol, not benchmark performance."""
import json
import numpy as np
import pytest
import trimesh
from three_d_rsi.common import PROJECT
from three_d_rsi.gt.geometry_v2 import build_geometry
from synthetic import commit_entities
from three_d_rsi.numeric_evaluator import evaluate_arrays,aggregate,region_span,chamfer

@pytest.fixture(scope='module')
def fixture():
    meshes=[]
    for center in [-2,2]:
        m=trimesh.creation.box(extents=[1,1,1 if center<0 else 1.5]);m.apply_translation([center,0,0]);meshes.append(m)
    mesh=trimesh.util.concatenate(meshes);v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
    p=json.loads((Path(__file__).parent/'fixtures/geometry_protocol.json').read_text());p.update(surface_samples=2048,curvature_anchors=32,minimum_region_samples=16,K_cap=8)
    a,geo=build_geometry(v,f,p);ea,e=commit_entities(v,f,np.repeat([0,1],12),{'source_sha256':'test'},{'source_sha256':'test','entities':[{'source_ids':[0]},{'source_ids':[1]}]});a.update(ea)
    g=dict(geometry=geo,protocol=p,entities=e);cfg=json.loads((PROJECT/'configs/evaluator.release-six-v1.2.json').read_text());cfg.update(surface_samples=2048,edge_samples=1024)
    return g,a,v,f,cfg

def test_self_translation_reorder_and_scale(fixture):
    g,a,v,f,cfg=fixture
    self_=evaluate_arrays(g,a,v,f,cfg,False);translated=evaluate_arrays(g,a,v+[17,-9,4],f[::-1],cfg,False)
    for result in [self_,translated]:
        assert result['geometry']['surface']['global_']['f1']==1
        assert result['geometry']['surface']['global_']['normalized_chamfer']<1e-12
        assert result['geometry']['detail']['sharp_edges']['thresholds'][0]['fscore']==1
    scaled=evaluate_arrays(g,a,v*1.2,f,cfg,False)
    assert scaled['geometry']['surface']['global_']['f1']<1
    surface=scaled['geometry']['surface']['global_']
    assert surface['chamfer_l1_m']==pytest.approx(surface['normalized_chamfer']*g['geometry']['diagonal_m'])
    assert surface['chamfer_l2_m2']>0
    assert [x['f1'] for x in surface['thresholds']]==sorted(x['f1'] for x in surface['thresholds'])
    assert all('normalized_chamfer' in x for x in scaled['geometry']['surface']['regions'])
    assert all(abs(x['signed_relative_error']-.2)<1e-12 for x in scaled['geometry']['dimensions']['axes'])


def test_extra_surface_lowers_precision(fixture):
    g,a,v,f,cfg=fixture
    # Add an interior disconnected surface while preserving overall bounding box.
    m=trimesh.creation.box(extents=[.8,.8,.8]);vv=np.vstack([v,m.vertices]);ff=np.vstack([f,m.faces+len(v)])
    result=evaluate_arrays(g,a,vv,ff,cfg,False)
    surface=result['geometry']['surface']['global_'];assert surface['recall']==1 and surface['precision']<.9


def test_invalid_not_zero_and_valid_only(fixture):
    g,a,v,f,cfg=fixture
    with pytest.raises(ValueError):evaluate_arrays(g,a,v*np.nan,f,cfg,False)
    valid=evaluate_arrays(g,a,v,f,cfg,False);r=aggregate([valid,dict(status='invalid_prediction')])
    assert r==dict(attempted=2,valid=1,valid_rate=.5,surface_f1_mean=1.)

def test_chamfer_area_weights_units_and_missing_support():
    result=chamfer(np.array([1.,3.]),np.array([2.]),np.array([3.,1.]),np.array([4.]),10.)
    assert result['chamfer_l1_m']==3.5
    assert result['chamfer_l2_m2']==7.
    assert result['normalized_chamfer']==.35
    result=chamfer(np.array([1.]),np.array([]),np.array([1.]),np.array([]),10.)
    assert result['chamfer_status']=='missing_directional_support'
    assert result['normalized_chamfer'] is None
    assert result['gt_to_prediction_mean_m']==1.


@pytest.mark.parametrize('scale',[1e-4,.01,1.,10000.])
def test_exact_surface_small_triangle_scale(scale):
    from three_d_rsi.numeric_evaluator import ExactSurface
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])*scale
    q=ExactSurface(v,np.array([[0,1,2]]))
    points=np.array([[.2,.3,0.],[.2,.3,.1],[1.,1.,0.]])*scale
    closest,distance,ids=q.nearest(points)
    np.testing.assert_allclose(distance/scale,[0.,.1,2**-.5],atol=1e-12)
    np.testing.assert_allclose(closest/scale,[[.2,.3,0.],[.2,.3,0.],[.5,.5,0.]],atol=1e-12)


def test_one_percent_global_and_regional_thresholds(fixture):
    from three_d_rsi.numeric_evaluator import default_config
    g,a,v,f,_=fixture
    cfg=default_config({'schema_version':'rsi-gt-1.1'})
    assert cfg['surface_relative_tau']==cfg['sharp_relative_tau']==.01
    cfg.update(surface_samples=2048,edge_samples=1024)
    result=evaluate_arrays(g,a,v*1.01,f,cfg,False)['geometry']
    assert result['surface']['global_']['tau_m']==result['detail']['sharp_edges']['thresholds'][0]['absolute_tau_m']
    regions={r['region_id']:r for r in result['surface']['regions']}
    for row in result['detail']['sharp_edges']['regions']:
        assert row['tau_m']==pytest.approx(.01*region_span(a,row['region_id']))
        assert row['tau_m']==regions[row['region_id']]['tau_m']

def test_structure_channel_is_absent(fixture):
    g,a,v,f,cfg=fixture
    result=evaluate_arrays(g,a,v,f,cfg,False)
    assert result['geometry']['surface']['global_']['f1']==1
    assert 'relative_structure' not in result['geometry']


@pytest.mark.parametrize('scale',[1.,1.2])
def test_full_geometry_and_curvature_preserve_legacy_queries(fixture,monkeypatch,scale):
    import three_d_rsi.numeric_evaluator as evaluator
    from three_d_rsi.geometry.curvature import PROTOCOL
    g,a,v,f,cfg=fixture
    g={**g,'protocol':{**g['protocol'],**PROTOCOL}}
    actual=evaluator.evaluate_arrays(g,a,v*scale,f,cfg,True)
    class Reference(evaluator.LegacyExactSurface):
        def nearest(self,points,**kwargs):return super().nearest(points)
    monkeypatch.setattr(evaluator,'ExactSurface',Reference)
    expected=evaluator.evaluate_arrays(g,a,v*scale,f,cfg,True)
    actual.pop('seconds');expected.pop('seconds')
    assert actual==expected
