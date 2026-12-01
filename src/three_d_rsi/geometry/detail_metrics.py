"""GT-frozen fine geometry metrics, independent of source tessellation counts.

Sharp feature classification is exact point-to-segment at each tested threshold.
A spatial covering of segments bounds the candidates; it is not a pointcloud
substitute for the segment-distance decision. Sampling along source features is
Monte Carlo quadrature of their arc length, with a fixed seed.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from three_d_rsi.geometry.surface_sampling import sample
from three_d_rsi.geometry.voxel_density import indices


def sharp_features(mesh, diagonal, angle=30., weld_grid_relative=1e-8):
    vertices, faces = mesh['vertices'], mesh['faces']
    if not np.isfinite(diagonal) or diagonal <= 0 or not 0 < angle < 180:
        raise ValueError('Invalid feature scale or sharp angle')
    step = diagonal * weld_grid_relative
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Positive welding grid required')
    quantized = np.rint((vertices - vertices.min(0)) / step).astype(np.int64)
    _, representatives, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    mapped = inverse[faces]
    noncollapsed = (mapped[:,0] != mapped[:,1]) & (mapped[:,0] != mapped[:,2]) & (mapped[:,1] != mapped[:,2])
    mapped = mapped[noncollapsed]
    # Multiple identical surfaces do not manufacture sharp edges through adjacency.
    _, unique_faces = np.unique(np.sort(mapped, axis=1), axis=0, return_index=True)
    duplicate_count = len(mapped) - len(unique_faces)
    mapped = mapped[np.sort(unique_faces)]
    vv = vertices[representatives]
    triangles = vv[mapped]
    normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    norm = np.linalg.norm(normals, axis=1)
    valid = norm > 0
    mapped, normals = mapped[valid], normals[valid] / norm[valid,None]
    directed = np.concatenate([mapped[:,[0,1]],mapped[:,[1,2]],mapped[:,[2,0]]])
    face_ids = np.tile(np.arange(len(mapped)), 3)
    edges = np.sort(directed, axis=1)
    order = np.lexsort((edges[:,1],edges[:,0]))
    edges, directed, face_ids = edges[order], directed[order], face_ids[order]
    starts = np.r_[0,np.flatnonzero(np.any(edges[1:] != edges[:-1],axis=1))+1]
    counts = np.diff(np.r_[starts,len(edges)])
    pairs = starts[counts==2]
    consistent = directed[pairs,0] == directed[pairs+1,1]
    winding_errors = int((~consistent).sum())
    pairs = pairs[consistent]
    dots = np.einsum('ij,ij->i',normals[face_ids[pairs]],normals[face_ids[pairs+1]])
    selected = pairs[dots < np.cos(np.deg2rad(angle))]
    segments = vv[edges[selected]]
    lengths = np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
    lengths_valid = lengths > 0
    segments, lengths = segments[lengths_valid], lengths[lengths_valid]
    return dict(segments=segments,lengths=lengths,diagnostics=dict(
        original_vertices=len(vertices), welded_vertices=len(vv),
        collapsed_faces=int((~noncollapsed).sum()),duplicate_faces_removed=duplicate_count,
        boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()),
        inconsistent_winding_edges=winding_errors,sharp_edges=len(segments),
        sharp_length_m=float(lengths.sum()),sharp_length_over_gt_diagonal=float(lengths.sum()/diagonal),
        weld_grid_m=float(step),welding='quantized geometric adjacency on analysis copy; no source mutation',
        angle_degrees=float(angle)))


def sample_edges(features, count, seed):
    lengths = features['lengths']
    if len(lengths)==0:
        return np.empty((0,3))
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(lengths), count, p=lengths/lengths.sum())
    seg = features['segments'][selected]
    t = rng.random((count,1))
    return seg[:,0]*(1-t)+seg[:,1]*t


def segment_distance(points, segments):
    """Paired point/segment distance; also supports one point and many segments."""
    v = segments[:,1]-segments[:,0]
    t = np.einsum('ij,ij->i', points-segments[:,0],v)/np.einsum('ij,ij->i',v,v)
    nearest = segments[:,0]+np.clip(t,0,1)[:,None]*v
    return np.linalg.norm(points-nearest,axis=1)


class EdgeIndex:
    def __init__(self, segments, minimum_tau, max_points=2000000):
        self.segments = np.asarray(segments)
        if len(segments)==0:
            self.tree=None; self.radius=0.;return
        lengths = np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
        spacing = float(minimum_tau)/2
        # Every segment has at least one center. Never drop features for budget.
        budget=max(max_points,len(segments))
        while True:
            counts=np.maximum(1,np.ceil(lengths/spacing).astype(np.int64))
            if counts.sum()<=budget:break
            spacing*=max(1.1,float(counts.sum()/budget))
        owner=np.repeat(np.arange(len(segments)),counts)
        offsets=np.repeat(np.cumsum(counts)-counts,counts)
        local=np.arange(len(owner))-offsets
        t=(local+.5)/counts[owner]
        centers=segments[owner,0]+t[:,None]*(segments[owner,1]-segments[owner,0])
        self.tree=cKDTree(centers);self.owner=owner
        self.radius=float(np.max(lengths/counts)/2)

    def coverage(self, points, taus):
        if self.tree is None:return [np.zeros(len(points),dtype=bool) for _ in taus]
        ds, nearest=self.tree.query(points,workers=1)
        upper=segment_distance(points,self.segments[self.owner[nearest]])
        result=[]
        for tau in taus:
            hits=upper<=tau
            uncertain=np.flatnonzero((~hits)&(ds-self.radius<=tau))
            for start in range(0,len(uncertain),512):
                ids=uncertain[start:start+512]
                candidates=self.tree.query_ball_point(points[ids],float(tau+self.radius)*(1+1e-12),workers=1)
                for idx,candidate in zip(ids,candidates):
                    owners=np.unique(self.owner[candidate])
                    if len(owners):hits[idx]=np.any(segment_distance(points[idx],self.segments[owners])<=tau)
            result.append(hits)
        return result


def sharp_scores(gt_features, pred_features, diagonal, settings):
    relative=settings['edge_relative_taus'];taus=np.asarray(relative)*diagonal
    gp=sample_edges(gt_features,settings['edge_samples'],settings['random_seed'])
    pp=sample_edges(pred_features,settings['edge_samples'],settings['random_seed']+1)
    if not len(gp):
        return dict(status='not_applicable',reason='GT has no reliable manifold sharp edges',
                    thresholds=[],prediction_sharp_length_m=float(pred_features['lengths'].sum()))
    gi=EdgeIndex(gt_features['segments'],min(taus),settings['edge_index_max_points'])
    pi=EdgeIndex(pred_features['segments'],min(taus),settings['edge_index_max_points'])
    recalls=pi.coverage(gp,taus)
    precisions=gi.coverage(pp,taus) if len(pp) else [np.zeros(0,dtype=bool) for _ in taus]
    entries=[]
    for rt,t,r,p in zip(relative,taus,recalls,precisions):
        recall=float(r.mean());precision=float(p.mean()) if len(p) else 0.
        entries.append(dict(relative_tau=float(rt),absolute_tau_m=float(t),precision=precision,
            recall=recall,fscore=2*precision*recall/(precision+recall) if precision+recall else 0.))
    return dict(status='computed',method='arc_length_source_sampling_exact_segment_thresholds',
                samples_per_nonempty_shape=settings['edge_samples'],thresholds=entries,
                gt_index_cover_radius_m=gi.radius,prediction_index_cover_radius_m=pi.radius)


def density_detail_scores(samples,density,gt_distances,settings):
    """Same GT points and distance array for all frozen density-region comparisons."""
    result={}
    for n in settings['density_resolutions']:
        rho=density[f'r{n}_density'];stable=density[f'r{n}_stable']
        origin=density[f'r{n}_origin'];h=float(density[f'r{n}_voxel_size'])
        flat,inside=indices(samples,origin,h,n)
        if not inside.all():raise ValueError('GT points outside frozen grid')
        reliable=rho[stable & (rho>0)]
        if not len(reliable):
            result[str(n)]=dict(status='not_applicable',reason='No reliable density cells');continue
        p75,p90=np.percentile(reliable,[75,90]);values=rho.ravel()[flat]
        ok=stable.ravel()[flat] & (values>0)
        # Mutually exclusive, high wins ties. Empty bins are explicitly omitted.
        high=ok & (values>=p90);mid=ok & (~high) & (values>=p75);low=ok & (~high) & (~mid)
        regions={}
        for name,mask in [('all',np.ones(len(samples),dtype=bool)),('low',low),('medium',mid),('high',high),('unreliable',~ok)]:
            dd=gt_distances[mask]
            regions[name]=dict(status='computed' if len(dd) else 'not_applicable',sample_count=len(dd),
                area_fraction_estimate=float(mask.mean()),mean_gt_to_prediction_m=float(dd.mean()) if len(dd) else None,
                thresholds=[dict(h_fraction=float(fr),absolute_tau_m=float(h*fr),
                    recall=float(np.mean(dd<=h*fr)) if len(dd) else None) for fr in settings['density_local_h_fractions']])
        result[str(n)]=dict(status='computed',voxel_size_m=h,p75=float(p75),p90=float(p90),
                            ties='high >= P90, medium >= P75 and < P90, low < P75; stable positive only',regions=regions)
    return result
