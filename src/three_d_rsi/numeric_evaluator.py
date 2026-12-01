"""Six separate numeric metrics over validated mesh arrays and two-file GT.

Submission extraction and isolation are the experiment controller's responsibility.
Metric aggregation preserves channel separation and never combines a total score.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from three_d_rsi.common import PROJECT,save,sha
from three_d_rsi.geometry.surface_sampling import sample,areas
from three_d_rsi.geometry.mesh_io import validate_mesh
from three_d_rsi.geometry.detail_metrics import sharp_features,sharp_scores,sample_edges
from three_d_rsi.gt.geometry_v2 import route,sharp_proximity
from three_d_rsi.gt.reader import load

class LegacyExactSurface:
    def __init__(self,v,f,chunk=128):
        import trimesh
        import rtree  # required; never silently substitute a point cloud
        self.mesh=trimesh.Trimesh(vertices=v,faces=f,process=False);self.chunk=chunk
    def nearest(self,points):
        if not len(points):return np.empty((0,3)),np.empty(0),np.empty(0,dtype=int)
        from trimesh.proximity import nearby_faces
        batches=[]
        for start in range(0,len(points),self.chunk):
            query=np.asarray(points[start:start+self.chunk],dtype=float)
            candidates=nearby_faces(self.mesh,query)
            counts=np.array([len(x) for x in candidates]);ids=np.concatenate(candidates)
            repeated=np.repeat(query,counts,axis=0)
            closest=closest_triangles(self.mesh.triangles[ids],repeated)
            distances=np.sum((closest-repeated)**2,axis=1)
            boundaries=np.r_[0,np.cumsum(counts)]
            selected=np.array([lo+np.argmin(distances[lo:hi]) for lo,hi in zip(boundaries[:-1],boundaries[1:])])
            batches.append((closest[selected],np.sqrt(distances[selected]),ids[selected]))
        return tuple(np.concatenate([x[k] for x in batches]) for k in range(3))

class ExactSurface(LegacyExactSurface):
    def __init__(self,v,f,chunk=128):
        super().__init__(v,f,chunk)
        from three_d_rsi.geometry.triangle_bvh import TriangleBVH
        self.index=TriangleBVH(v,f,closest_triangles,super().nearest)

    def nearest(self,points,preserve_face=True,preserve_point=True):
        return self.index.nearest(points,preserve_face=preserve_face,preserve_point=preserve_point)

def closest_triangles(triangles,points):
    """Closest point via plane interior or three segments, in per-face units.

    Avoid absolute tolerances on dot/cross products (units m²/m⁴). Degenerate
    triangles reduce to segments. No mesh rescaling/alignment is introduced.
    """
    origin=triangles[:,0];edges=triangles-origin[:,None,:]
    scale=np.linalg.norm(edges,axis=2).max(axis=1);scale=np.where(scale>0,scale,1.)
    t=edges/scale[:,None,None];p=(points-origin)/scale[:,None]
    b=t[:,1];c=t[:,2];n=np.cross(b,c);nn=np.sum(n*n,axis=1)
    height=np.divide(np.sum(p*n,axis=1),nn,out=np.zeros(len(p)),where=nn>0)
    plane=p-height[:,None]*n
    u=np.divide(np.sum(np.cross(plane,c)*n,axis=1),nn,out=np.zeros(len(p)),where=nn>0)
    w=np.divide(np.sum(np.cross(b,plane)*n,axis=1),nn,out=np.zeros(len(p)),where=nn>0)
    interior=(nn>0)&(u>=0)&(w>=0)&(u+w<=1)
    options=[]
    for i,j in [(0,1),(1,2),(2,0)]:
        e=t[:,j]-t[:,i];den=np.sum(e*e,axis=1)
        f=np.divide(np.sum((p-t[:,i])*e,axis=1),den,out=np.zeros(len(p)),where=den>0)
        options.append(t[:,i]+np.clip(f,0,1)[:,None]*e)
    options=np.stack(options,axis=1);d=np.sum((options-p[:,None,:])**2,axis=2)
    result=options[np.arange(len(p)),np.argmin(d,axis=1)];result[interior]=plane[interior]
    return origin+result*scale[:,None]

def average(x,w):
    return float(np.average(x,weights=w)) if len(x) and np.sum(w)>0 else None

def prf(gd,pd,gw,pw,tau):
    recall=average(gd<=tau,gw);precision=average(pd<=tau,pw)
    # An absent prediction in a GT region has recall/F1 zero, not N/A.
    precision=0. if precision is None else precision
    return dict(precision=precision,recall=recall,f1=(2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0.),tau_m=float(tau))

def chamfer(gd,pd,gw,pw,diagonal):
    """Sum of two directional area means; L1 uses Euclidean (not L1-norm) distance.

    A missing directional support has no finite symmetric CD. Keep null and
    coverage status instead of discarding the missing region or emitting zero.
    """
    forward=average(gd,gw);backward=average(pd,pw)
    valid=forward is not None and backward is not None
    l1=forward+backward if valid else None
    l2=average(gd**2,gw)+average(pd**2,pw) if valid else None
    return dict(chamfer_status='computed' if valid else 'missing_directional_support',
        gt_to_prediction_mean_m=forward,prediction_to_gt_mean_m=backward,
        chamfer_l1_m=l1,chamfer_l2_m2=l2,
        normalized_chamfer=l1/diagonal if valid else None)

def normals(v,f):
    t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return n/np.linalg.norm(n,axis=1)[:,None]

def region_bounds(a,rid):
    pieces=[];ids=np.flatnonzero(a['face_region']==rid)
    if len(ids):pieces.append(a['vertices_m'][a['triangles'][ids]].reshape(-1,3))
    ids=np.flatnonzero(a['fragment_region']==rid)
    if len(ids):
        tri=a['vertices_m'][a['triangles'][a['fragment_face'][ids]]]
        pieces.append(np.einsum('nij,njk->nik',a['fragment_barycentric'][ids],tri).reshape(-1,3))
    if not pieces:return None
    return np.min([x.min(0) for x in pieces],axis=0),np.max([x.max(0) for x in pieces],axis=0)

def region_span(a,rid):
    bounds=region_bounds(a,rid)
    return float(np.linalg.norm(bounds[1]-bounds[0])) if bounds is not None else 0.

def region_location(bounds,center,diagonal):
    """Normalized exact regional AABB; no mesh, absolute scale or part labels."""
    if bounds is None:return None
    low,high=[(x-center)/diagonal for x in bounds]
    return dict(frame='gt_bbox_center_over_diagonal',center=((low+high)/2).tolist(),
                bbox_min=low.tolist(),bbox_max=high.tolist())

def regional_sharp(gf,pf,gquery,a,D,cfg):
    gx=sample_edges(gf,cfg['edge_samples'],cfg['seed']);px=sample_edges(pf,cfg['edge_samples'],cfg['seed']+1)
    gr=route(gx,a['region_tree'],a['region_leaf_nodes']);pr=route(gquery.nearest(px,preserve_face=False)[0],a['region_tree'],a['region_leaf_nodes'])
    regional_tau=cfg.get('sharp_region_relative_tau')
    if regional_tau is None:
        gh=sharp_proximity(pf['segments'],gx,cfg['sharp_relative_tau']*D)
        ph=sharp_proximity(gf['segments'],px,cfg['sharp_relative_tau']*D)
    rows=[]
    for rid in np.unique(a['sample_region']):
        gm=gr==rid;pm=pr==rid
        tau=min(cfg['sharp_relative_tau']*D,regional_tau*region_span(a,rid)) if regional_tau is not None else cfg['sharp_relative_tau']*D
        rh=sharp_proximity(pf['segments'],gx[gm],tau) if regional_tau is not None else gh[gm]
        phit=sharp_proximity(gf['segments'],px[pm],tau) if regional_tau is not None else ph[pm]
        r=float(rh.mean()) if gm.any() else None;p=float(phit.mean()) if pm.any() else 0.
        row=dict(region_id=int(rid),status='computed' if gm.any() else 'no_sampled_GT_sharp_support',recall=r,precision=p,f1=2*p*r/(p+r) if r is not None and p+r else 0. if r is not None else None,gt_edge_samples=int(gm.sum()),prediction_edge_samples=int(pm.sum()))
        if regional_tau is not None:row['tau_m']=float(tau)
        rows.append(row)
    return rows

def curvature_scores(g,a,pv,pf,px,pface,pquery,features,cfg,gd):
    from three_d_rsi.geometry.curvature import score_prediction
    return score_prediction(g,a,pv,pf,pquery,features,cfg)


def evaluate_arrays(g,a,vertices,faces,cfg=None,with_curvature=True):
    cfg=cfg or default_config(g);start=time.monotonic()
    if g.get('schema_version') is not None and cfg.get('schema_version')!=default_config(g)['schema_version']:
        raise ValueError('Evaluator protocol does not match the GT version')
    mesh=validate_mesh(vertices,faces);pv=mesh['vertices'];pf=mesh['faces'];gv=a['vertices_m'];gf=a['triangles']
    D=float(g['geometry']['diagonal_m'])
    if not np.isfinite(D) or D<=0:raise ValueError('Invalid GT scale')
    shift=(gv.min(0)+gv.max(0)-pv.min(0)-pv.max(0))/2;pv=pv+shift
    px,pface=sample(pv,pf,cfg['surface_samples'],cfg['seed']);pw=np.full(len(px),areas(pv,pf).sum()/len(px))
    gx=a['sample_xyz'];gw=a['sample_weight'];gquery=ExactSurface(gv,gf,cfg['query_chunk']);pquery=ExactSurface(pv,pf,cfg['query_chunk'])
    # GT recall consumes distances only; region routing also consumes points.
    # Curvature retains the default legacy tie selection for face normals.
    _,gd,_=pquery.nearest(gx,preserve_face=False,preserve_point=False);pg,pd,_=gquery.nearest(px,preserve_face=False)
    global_=prf(gd,pd,gw,pw,cfg['surface_relative_tau']*D)
    global_.update(chamfer(gd,pd,gw,pw,D))
    global_['thresholds']=[dict(relative_tau=float(t),**prf(gd,pd,gw,pw,t*D))
        for t in cfg.get('surface_relative_taus',[cfg['surface_relative_tau']])]
    # Prediction mass is assigned through its closest GT point; extra mass stays
    # in global Precision even when it falls outside every visible region.
    pregion=route(pg,a['region_tree'],a['region_leaf_nodes']);regions=[];gcenter=(gv.min(0)+gv.max(0))/2
    for rid in np.unique(a['sample_region']):
        gm=a['sample_region']==rid;pm=pregion==rid;bounds=region_bounds(a,rid)
        span=float(np.linalg.norm(bounds[1]-bounds[0])) if bounds is not None else 0.
        row=prf(gd[gm],pd[pm],gw[gm],pw[pm],min(cfg['surface_relative_tau']*D,cfg['region_relative_tau']*span))
        row.update(chamfer(gd[gm],pd[pm],gw[gm],pw[pm],D))
        row.update(region_id=int(rid),gt_area_fraction=float(gw[gm].sum()/gw.sum()),pred_area_fraction=float(pw[pm].sum()/pw.sum()),span_status='exact_GT_triangle_fragments',location=region_location(bounds,gcenter,D));regions.append(row)
    dimensions=[];gsize=np.ptp(gv,axis=0);psize=np.ptp(pv,axis=0)
    for axis,target,actual in zip('xyz',gsize,psize):
        error=float(actual-target);dimensions.append(dict(axis=axis,absolute_error_m=abs(error),signed_error_m=error,signed_relative_error=error/float(target) if target>D*1e-12 else None,absolute_relative_error=abs(error)/float(target) if target>D*1e-12 else None))
    pftr=sharp_features({'vertices':pv,'faces':pf},D,g['protocol']['sharp_angle_degrees'],g['protocol']['analysis_weld_relative']);gftr=dict(segments=a['sharp_edges'],lengths=a['sharp_lengths_m'])
    sharp=sharp_scores(gftr,pftr,D,dict(edge_relative_taus=[cfg['sharp_relative_tau']],edge_samples=cfg['edge_samples'],random_seed=cfg['seed'],edge_index_max_points=2000000))
    sharp['regions']=regional_sharp(gftr,pftr,gquery,a,D,cfg)
    curvature=curvature_scores(g,a,pv,pf,px,pface,pquery,pftr,cfg,gd) if with_curvature else dict(status='not_requested')
    result=dict(schema_version=cfg['schema_version'],status='computed',calibration_status=cfg['calibration_status'],alignment='global_bbox_center_translation_xyz',geometry=dict(surface=dict(status='computed',global_=global_,regions=regions,distance_backend='triangle_bvh_dimensionless_v2',gt_samples=len(gx),prediction_samples=len(px)),detail=dict(sharp_edges=sharp,curvature=curvature),dimensions=dict(status='computed',axes=dimensions)),semantic={x:dict(status='not_requested') for x in ['uni3d','dinov2']},seconds=time.monotonic()-start)
    if cfg.get('detail_combination')=='geometric-mean-gt-edge-fallback-v2':
        from three_d_rsi.geometry.detail_score import combine
        result['geometry']['detail']['combined']=combine(sharp,curvature)
    return result

def default_config(g):
    if g.get('schema_version') != 'rsi-gt-1.1':
        raise ValueError('This release requires rsi-gt-1.1; use historical code for older GT')
    return json.loads((PROJECT/'configs/evaluator.release-six-v1.2.json').read_text())

def aggregate(reports):
    """Valid-only quality, paired with explicit attempted/valid counts."""
    values=[r['geometry']['surface']['global_']['f1'] for r in reports if r.get('status')=='computed']
    return dict(attempted=len(reports),valid=len(values),valid_rate=len(values)/len(reports) if reports else None,surface_f1_mean=float(np.mean(values)) if values else None)


def aggregate_six(reports):
    from three_d_rsi.metrics import aggregate
    return aggregate(reports)


# Compatibility name for existing controllers; returns the current six columns.
aggregate_seven=aggregate_six
