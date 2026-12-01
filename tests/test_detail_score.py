import numpy as np
from three_d_rsi.geometry.curvature import summarize
from three_d_rsi.geometry.detail_score import combine,scale_mean

def test_pointwise_nonlinear_similarity_and_fixed_missing_denominator():
    ref=dict(radii=[1.],valid=np.ones((2,1),bool),values=np.zeros((2,1,2)))
    pred=dict(valid=np.ones((2,1),bool),values=np.array([[[0.,0.]],[[3.,0.]]]))
    rows=summarize(ref,pred,np.array([1.,3.]),np.ones(2,bool),True)
    assert rows[0]['similarity']==(1+3*.25)/4
    assert scale_mean(rows)==rows[0]['similarity']
    pred['valid'][1]=False
    assert summarize(ref,pred,np.array([1.,3.]),np.ones(2,bool),True)[0]['similarity']==.25
    pred['valid'][:]=False
    assert summarize(ref,pred,np.array([1.,3.]),np.ones(2,bool),True)[0]['similarity']==0
    ref['valid'][:]=False
    assert summarize(ref,pred,np.array([1.,3.]),np.ones(2,bool),True)[0]['similarity'] is None

def test_combination_keeps_NA_zero_and_partial():
    e=dict(status='computed',thresholds=[dict(fscore=.25)])
    assert combine(e,dict(status='partial',score=1.))==dict(status='partial',score=.5,edge_score=.25,curvature_score=1.,method='geometric-mean-gt-edge-fallback-v2')
    assert combine(e,dict(status='partial',score=0.))['score']==0
    assert combine(e,dict(status='not_applicable',score=None))['score'] is None
    assert combine(dict(status='not_applicable',thresholds=[]),dict(status='computed',score=1))['score'] is None
    assert combine(e,dict(status='not_requested'))['status']=='unavailable'


def test_exact_length_binned_neighborhood_matches_legacy():
    import trimesh
    from three_d_rsi.geometry.curvature import LocalSmoothNeighborhood,LegacyLocalSmoothNeighborhood
    from three_d_rsi.geometry.detail_metrics import EdgeIndex
    from three_d_rsi.geometry.surface_sampling import sample
    m=trimesh.util.concatenate([trimesh.creation.icosphere(subdivisions=2),trimesh.creation.box(extents=[100,.1,.1])])
    v,f=np.asarray(m.vertices),np.asarray(m.faces);D=np.linalg.norm(np.ptp(v,axis=0))
    old=LegacyLocalSmoothNeighborhood(v,f,D,.01);old.index=EdgeIndex(old.segments,.01,max_points=1)
    new=LocalSmoothNeighborhood(v,f,D,.01);centers,fi=sample(v,f,64,123)
    np.testing.assert_array_equal(old.face_unique,new.face_unique)
    for c,i in zip(centers,fi):
        for h in [.01,.1,1.]:
            np.testing.assert_array_equal(old.faces_for(c,h,old.face_unique[i]),new.faces_for(c,h,new.face_unique[i]))
