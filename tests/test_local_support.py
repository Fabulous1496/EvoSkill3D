import numpy as np
from three_d_rsi.geometry.local_support import LocalSupport
from three_d_rsi.geometry.curvature import fit_sheet_curvature

def test_bounded_support_on_large_triangle_and_determinism():
    v=np.array([[-100.,-100,0],[100,-100,0],[0,100,0]])
    f=np.array([[0,1,2]]);normal=np.array([[0.,0,1]])
    refill=LocalSupport(v,f,np.array([0]),normal,42)
    x,n=refill(np.zeros(3),.01,np.array([0]),0,0)
    y,_=refill(np.zeros(3),.01,np.array([0]),0,0)
    assert 100<len(x)<=256 and np.array_equal(x,y)
    assert np.max(np.linalg.norm(x,axis=1))<=.01 and (x[:,2]==0).all()
    assert (n==normal).all()

def test_refill_only_insufficient_support_and_respects_exclusion():
    v=np.array([[-10.,-10,0],[10,-10,0],[0,10,0]])
    normal=np.array([[0.,0,1]])
    refill=LocalSupport(v,np.array([[0,1,2]]),np.array([0]),normal,42)
    class Neighborhood:
        def faces_for(self,*args):return np.array([0])
    p=dict(minimum_neighbors=12,curvature_max_neighbors=256,curvature_neighbor_normal_cosine=.9,
        curvature_condition_max=1e8,curvature_residual_relative_max=.1)
    args=(np.array([[0.,0,0]]),normal,np.array([0]),np.zeros((2,3)),np.tile(normal,(2,1)),np.array([0,0]),[.01],p,np.array([False,True]),Neighborhood())
    old,reason,_=fit_sheet_curvature(*args)
    new,reasons,_=fit_sheet_curvature(*args,refill=refill)
    assert reason[0,0]=='too_few_neighbors' and reasons[0,0]=='valid'
    assert reasons[1,0]=='excluded' and refill.attempts==1
    assert np.allclose(new[0,0],0) and np.isnan(new[1,0]).all()
