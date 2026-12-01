import numpy as np
import trimesh
from three_d_rsi.geometry.curvature import fit_sheet_curvature, smooth_face_labels, summarize

PROTOCOL=dict(minimum_neighbors=12,curvature_condition_max=10000.,curvature_residual_relative_max=.05,curvature_max_neighbors=256,curvature_neighbor_normal_cosine=.9)

def fit(points,normals,labels=None,excluded=False,h=.1,center_label=0):
    if labels is None:labels=np.zeros(len(points),int)
    return fit_sheet_curvature(points,normals,labels,np.array([[0.,0.,0.]]),np.array([[0.,0.,1.]]),np.array([center_label]),[h],PROTOCOL,[excluded])

def grid():
    return np.array([(x,y) for x in np.linspace(-.15,.15,61) for y in np.linspace(-.15,.15,61)])

def test_exact_quadrics_and_scale():
    xy=grid()
    for a,c,expected in [(0.,0.,[0.,0.]),(1.,1.,[1.,1.]),(1.,-1.,[0.,-1.]),(1.,0.,[.5,0.])]:
        p=np.column_stack([xy,.5*(a*xy[:,0]**2+c*xy[:,1]**2)])
        n=np.column_stack([-a*xy[:,0],-c*xy[:,1],np.ones(len(xy))]);n/=np.linalg.norm(n,axis=1)[:,None]
        v,r,_=fit(p,n)
        assert r[0,0]=='valid'
        np.testing.assert_allclose(v[0,0],expected,atol=1e-10)
        scaled,rr,_=fit(p*7,n,h=.7)
        assert rr[0,0]=='valid'
        np.testing.assert_allclose(scaled[0,0]*[7,49],expected,atol=1e-10)

def test_sphere_and_cylinder_curvature():
    xy=grid()
    for sphere,expected in [(True,[1.,1.]),(False,[.5,0.])]:
        r2=(xy**2).sum(1) if sphere else xy[:,0]**2
        z=1-np.sqrt(1-r2)
        p=np.column_stack([xy,z])
        n=np.column_stack([-xy[:,0],-xy[:,1] if sphere else np.zeros(len(xy)),np.sqrt(1-r2)])
        n/=np.linalg.norm(n,axis=1)[:,None]
        v,r,_=fit(p,n,h=.05)
        assert r[0,0]=='valid'
        np.testing.assert_allclose(v[0,0],expected,atol=.004)

def test_opposing_and_same_facing_disconnected_layers():
    xy=grid();p=np.column_stack([xy,np.zeros(len(xy))]);normal=np.tile([0.,0.,1.],(len(p),1))
    for direction in [-1,1]:
        both=np.vstack([p,p+[0,0,.02]])
        labels=np.r_[np.zeros(len(p),int),np.ones(len(p),int)]
        v,r,_=fit(both,np.vstack([normal,normal*direction]),labels)
        assert r[0,0]=='valid'
        np.testing.assert_allclose(v[0,0],[0,0],atol=1e-12)

def test_insufficient_and_degenerate_support_remain_invalid():
    p=np.column_stack([np.linspace(-.09,.09,30),np.zeros((30,2))]);n=np.tile([0.,0.,1.],(len(p),1))
    assert fit(p[:5],n[:5])[1][0,0]=='too_few_neighbors'
    assert fit(p,n)[1][0,0]=='rank_or_condition'
    assert fit(p,n,excluded=True)[1][0,0]=='excluded'

def test_sheet_labels_ignore_vertex_splitting_and_tessellation():
    box=trimesh.creation.box(extents=[1,1,.02]);D=np.linalg.norm([1,1,.02])
    for mesh in [box,box.subdivide()]:
        labels=smooth_face_labels(mesh.vertices,mesh.faces,D)
        assert len(np.unique(labels))==6
        split_vertices=mesh.vertices[mesh.faces].reshape(-1,3)
        split_faces=np.arange(len(split_vertices)).reshape(-1,3)
        split=smooth_face_labels(split_vertices,split_faces,D)
        np.testing.assert_array_equal(labels[:,None]==labels[None,:],split[:,None]==split[None,:])
        # Every flat side is one component, opposite sides remain separate.
        for label in np.unique(labels):
            normals=mesh.face_normals[labels==label]
            assert np.all(normals@normals[0]>.999)

def test_smooth_sphere_stays_connected():
    mesh=trimesh.creation.icosphere(subdivisions=3)
    labels=smooth_face_labels(mesh.vertices,mesh.faces,np.linalg.norm(np.ptp(mesh.vertices,axis=0)))
    assert len(np.unique(labels))==1

def test_errors_detect_curvature_change_and_do_not_zero_missing():
    ref=dict(radii=np.array([.1]),valid=np.array([[True],[True]]),values=np.array([[[1.,1.]],[[1.,1.]]]))
    pred=dict(valid=np.array([[True],[False]]),values=np.array([[[0.,0.]],[[np.nan,np.nan]]]))
    score=summarize(ref,pred,np.ones(2),np.ones(2,bool))[0]
    assert score['coverage']==.5 and score['H_error']==.1
    np.testing.assert_allclose(score['K_error'],.01)
    pred['valid'][:]=False
    score=summarize(ref,pred,np.ones(2),np.ones(2,bool))[0]
    assert score['status']=='no_valid_correspondence' and score['H_error'] is None

def test_local_connectivity_does_not_walk_around_distant_bevel():
    from three_d_rsi.geometry.curvature import LocalSmoothNeighborhood
    from three_d_rsi.geometry.surface_sampling import sample
    profile=[]
    for cx,cz,start in [(.495,.005,0),(-.495,.005,90),(-.495,-.005,180),(.495,-.005,270)]:
        for angle in np.linspace(start,start+90,9):
            angle=np.deg2rad(angle)
            profile.append([cx+.005*np.cos(angle),cz+.005*np.sin(angle)])
    profile=np.array(profile);N=len(profile)
    vertices=np.array([[x,y,z] for y in [-1.,1.] for x,z in profile])
    faces=[]
    for i in range(N):
        j=(i+1)%N;faces.extend([[i,j,j+N],[i,j+N,i+N]])
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    D=np.linalg.norm(np.ptp(vertices,axis=0))
    sheet=smooth_face_labels(vertices,np.array(faces),D)
    assert len(np.unique(sheet))==1
    neighborhood=LocalSmoothNeighborhood(vertices,np.array(faces),D,.1)
    # Center of top planar face; lower planar face is nearby but only connected
    # through the far left/right rounded ends, outside this fitting ball.
    cf=next(i for i,t in enumerate(mesh.triangles) if np.allclose(t[:,2],.01))
    center=np.array([0.,0.,.01]);n=mesh.face_normals[cf]
    reachable=neighborhood.faces_for(center,.1,neighborhood.face_unique[cf])
    active=np.isin(neighborhood.face_unique,reachable)
    assert np.all(mesh.triangles[active,:,2]>.009)
    points,pfaces=sample(vertices,np.array(faces),200000,123)
    old=fit_sheet_curvature(points,mesh.face_normals[pfaces],sheet[pfaces],center[None,:],n[None,:],sheet[[cf]],[.1],PROTOCOL,[False])
    assert old[1][0,0]=='mixed_normals'
    new=fit_sheet_curvature(points,mesh.face_normals[pfaces],neighborhood.face_unique[pfaces],center[None,:],n[None,:],neighborhood.face_unique[[cf]],[.1],PROTOCOL,[False],neighborhood)
    assert new[1][0,0]=='valid'
    np.testing.assert_allclose(new[0][0,0],[0,0],atol=1e-10)
