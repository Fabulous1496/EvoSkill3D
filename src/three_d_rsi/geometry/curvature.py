"""Versioned curvature on local connected smooth sheets; support points are ephemeral.

Cached GT and prediction use the same operator. Missing support stays explicit.
The fixed-seed protocol does not imply cross-seed curvature calibration.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

VERSION = 'local-smooth-sheet-1.0'
SUPPORT_SAMPLES = 1000000
PROTOCOL = dict(curvature_algorithm=VERSION,
                curvature_support_samples=SUPPORT_SAMPLES,
                curvature_max_neighbors=256,
                curvature_neighbor_normal_cosine=0.9)


def validate_protocol(protocol):
    for key,value in PROTOCOL.items():
        if protocol.get(key)!=value:
            raise ValueError('Unsupported or mismatched curvature protocol: '+key)


def upgrade_metadata(g):
    import copy
    if g.get('schema_version')!='rsi-gt-1.0':
        raise ValueError('Curvature migration expects immutable rsi-gt-1.0 input')
    result=copy.deepcopy(g)
    result['schema_version']='rsi-gt-1.1'
    result['protocol'].update(PROTOCOL)
    return result


def smooth_face_labels(vertices, faces, diagonal, angle=30., weld_relative=1e-8, return_adjacency=False):
    """Join consistently wound manifold neighbors below the sharp-angle cutoff.

    Match the existing sharp extractor's geometric weld and duplicate policy.
    Return one sheet label per original face, -1 for degenerate weld faces.
    """
    q = np.rint((vertices-vertices.min(0))/(diagonal*weld_relative)).astype(np.int64)
    _, representative, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    mapped = inverse[faces]
    good = (mapped[:,0]!=mapped[:,1]) & (mapped[:,1]!=mapped[:,2]) & (mapped[:,0]!=mapped[:,2])
    original_ids = np.flatnonzero(good)
    mapped = mapped[good]
    if not len(mapped):
        result=np.full(len(faces),-1,dtype=np.int64)
        return (result, result.copy(), np.empty((0,2),int), np.empty((0,2,3))) if return_adjacency else result
    _, first, unique_inverse = np.unique(np.sort(mapped,axis=1),axis=0,return_index=True,return_inverse=True)
    unique = mapped[first]
    tri = vertices[representative][unique]
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    length = np.linalg.norm(normal,axis=1)
    normal = np.divide(normal,length[:,None],out=np.zeros_like(normal),where=length[:,None]>0)
    directed = np.concatenate([unique[:,[0,1]],unique[:,[1,2]],unique[:,[2,0]]])
    face_ids = np.tile(np.arange(len(unique)),3)
    edges = np.sort(directed,axis=1)
    order = np.lexsort((edges[:,1],edges[:,0]))
    edges,directed,face_ids = edges[order],directed[order],face_ids[order]
    starts = np.r_[0,np.flatnonzero(np.any(edges[1:]!=edges[:-1],axis=1))+1]
    counts = np.diff(np.r_[starts,len(edges)])
    pairs = starts[counts==2]
    consistent = directed[pairs,0]==directed[pairs+1,1]
    pairs = pairs[consistent]
    left,right = face_ids[pairs],face_ids[pairs+1]
    smooth = (np.einsum('ij,ij->i',normal[left],normal[right])>=np.cos(np.deg2rad(angle))) & (length[left]>0) & (length[right]>0)
    left,right = left[smooth],right[smooth]
    graph = coo_matrix((np.ones(len(left)),(left,right)),shape=(len(unique),len(unique))).tocsr()
    _,labels = connected_components(graph,directed=False)
    labels[length==0] = -1
    result = np.full(len(faces),-1,dtype=np.int64)
    result[original_ids] = labels[unique_inverse]
    if return_adjacency:
        face_unique=np.full(len(faces),-1,dtype=np.int64)
        face_unique[original_ids]=unique_inverse
        face_unique[original_ids[length[unique_inverse]==0]]=-1
        segments=vertices[representative][edges[pairs[smooth]]]
        return result,face_unique,np.column_stack([left,right]),segments
    return result


def fit_sheet_curvature(points, normals, point_labels, centers, center_normals,
                        center_labels, radii, protocol, excluded, neighborhood=None, refill=None):
    tree = cKDTree(points)
    values = np.full((len(centers),len(radii),2),np.nan)
    reasons = np.full((len(centers),len(radii)),'excluded',dtype='<U32')
    support = np.zeros(reasons.shape,dtype=np.int32)
    for i,(center,n) in enumerate(zip(centers,center_normals)):
        if excluded[i] or center_labels[i]<0:
            continue
        axis = np.eye(3)[np.argmin(abs(n))]
        u = np.cross(n,axis);u/=np.linalg.norm(u);w=np.cross(n,u)
        for j,h in enumerate(radii):
            ids = np.asarray(tree.query_ball_point(center,h),int)
            if neighborhood is None:
                ids = ids[point_labels[ids]==center_labels[i]]
            else:
                reachable=neighborhood.faces_for(center,h,center_labels[i])
                ids=ids[np.isin(point_labels[ids],reachable)]
            local_points=points[ids];local_normals=normals[ids]
            if len(ids)<protocol['minimum_neighbors'] and refill is not None:
                extra,extra_normals=refill(center,h,reachable,i,j)
                local_points=np.concatenate([local_points,extra]);local_normals=np.concatenate([local_normals,extra_normals])
            support[i,j] = len(local_points)
            if len(local_points)<protocol['minimum_neighbors']:
                reasons[i,j]='too_few_neighbors';continue
            limit=protocol['curvature_max_neighbors']
            if len(local_points)>limit:
                order=np.argsort(np.linalg.norm(local_points-center,axis=1),kind='stable')
                selected=order[np.linspace(0,len(order)-1,limit,dtype=int)]
                local_points=local_points[selected];local_normals=local_normals[selected]
            if np.mean(local_normals@n)<protocol['curvature_neighbor_normal_cosine']:
                reasons[i,j]='mixed_normals';continue
            delta=(local_points-center)/h;x=delta@u;y=delta@w;z=delta@n
            A=np.column_stack((x*x/2,x*y,y*y/2,x,y,np.ones(len(x))))
            coef,_,rank,s=np.linalg.lstsq(A,z,rcond=None)
            if rank<6 or s[-1]<=0 or s[0]/s[-1]>protocol['curvature_condition_max']:
                reasons[i,j]='rank_or_condition';continue
            if np.sqrt(np.mean((A@coef-z)**2))>protocol['curvature_residual_relative_max']:
                reasons[i,j]='residual';continue
            a,b,c,dx,dy,_=coef;den=1+dx*dx+dy*dy
            values[i,j]=[((1+dy*dy)*a-2*dx*dy*b+(1+dx*dx)*c)/(2*den**1.5)/h,(a*c-b*b)/(den*den*h*h)]
            reasons[i,j]='valid'
    return values,reasons,support


def summarize(reference, prediction, weights, mask, similarity=False):
    """Keep missing measurements explicit and separate support from error."""
    result=[]
    for j,h in enumerate(reference['radii']):
        eligible=mask & reference['valid'][:,j]
        paired=eligible & prediction['valid'][:,j]
        den=weights[eligible].sum()
        coverage=float(weights[paired].sum()/den) if den else None
        eh=h*np.abs(np.abs(prediction['values'][paired,j,0])-np.abs(reference['values'][paired,j,0]))
        ek=h*h*np.abs(prediction['values'][paired,j,1]-reference['values'][paired,j,1])
        result.append(dict(radius_m=float(h),status='computed' if paired.any() else 'no_valid_correspondence' if eligible.any() else 'not_applicable',
                           gt_valid_anchors=int(eligible.sum()),paired_valid_anchors=int(paired.sum()),coverage=coverage,
                           H_error=float(np.average(eh,weights=weights[paired])) if paired.any() else None,
                           K_error=float(np.average(ek,weights=weights[paired])) if paired.any() else None))
        if similarity:
            from three_d_rsi.geometry.detail_score import curvature_similarity
            result[-1]['similarity']=curvature_similarity(eh,ek,weights[paired],den)
    return result

from three_d_rsi.geometry.detail_metrics import EdgeIndex, segment_distance

class LocalSmoothNeighborhood:
    def __init__(self,vertices,faces,diagonal,minimum_radius,angle=30.,weld_relative=1e-8):
        _,self.face_unique,self.pairs,self.segments=smooth_face_labels(vertices,faces,diagonal,angle,weld_relative,return_adjacency=True)
        self.index=EdgeIndex(self.segments,minimum_radius,max_points=2000000)

    def faces_for(self,center,radius,center_face):
        """Reach faces only through smooth shared edges intersecting the ball.

        Each triangle/ball intersection is convex; traversal therefore stays
        in the connected surface patch containing the anchor. It cannot jump
        to a nearby sheet through a bevel outside the current ball.
        """
        if center_face<0:return np.empty(0,int)
        if self.index.tree is None:return np.array([center_face],int)
        candidates=self.index.tree.query_ball_point(center,(radius+self.index.radius)*(1+1e-12))
        owners=np.unique(self.index.owner[candidates])
        if not len(owners):return np.array([center_face],int)
        keep=segment_distance(center[None,:],self.segments[owners])<=radius
        graph={}
        for left,right in self.pairs[owners[keep]]:
            graph.setdefault(int(left),[]).append(int(right))
            graph.setdefault(int(right),[]).append(int(left))
        reached={int(center_face)};queue=[int(center_face)]
        while queue:
            for other in graph.get(queue.pop(),[]):
                if other not in reached:
                    reached.add(other);queue.append(other)
        return np.array(sorted(reached),int)


def fit_on_mesh(g,vertices,faces,centers,center_normals,center_faces,radii,excluded,refill_config=None):
    """Create and discard the same fixed-seed support for GT and prediction."""
    from three_d_rsi.geometry.surface_sampling import sample
    from three_d_rsi.numeric_evaluator import normals
    p=g['protocol'];validate_protocol(p)
    neighborhood=LocalSmoothNeighborhood(vertices,faces,g['geometry']['diagonal_m'],min(radii),p['sharp_angle_degrees'],p['analysis_weld_relative'])
    xyz,sample_faces=sample(vertices,faces,p['curvature_support_samples'],p['seed'])
    face_normal=normals(vertices,faces);labels=neighborhood.face_unique
    refill=None
    if refill_config and refill_config.get('curvature_local_refill')=='clipped-sheet-v1':
        from three_d_rsi.geometry.local_support import LocalSupport
        refill=LocalSupport(vertices,faces,labels,face_normal,p['seed'],
            refill_config['curvature_refill_samples'],refill_config['curvature_refill_max_faces'])
    return fit_sheet_curvature(xyz,face_normal[sample_faces],labels[sample_faces],centers,center_normals,
                               labels[center_faces],radii,p,excluded,neighborhood,refill)


def build_reference(g,a):
    """Return just the replacement arrays plus internal build diagnostics.

    Regenerate the old fixed sample to recover anchor face IDs only if all
    coordinates match exactly; otherwise use the exact surface query.
    """
    from three_d_rsi.numeric_evaluator import ExactSurface
    from three_d_rsi.geometry.surface_sampling import sample
    from three_d_rsi.gt.geometry_v2 import sharp_proximity
    validate_protocol(g['protocol'])
    p=g['protocol'];v,f=a['vertices_m'],a['triangles'];ids=a['curvature_sample_indices']
    centers=a['sample_xyz'][ids];radii=a['curvature_radii_m']
    regenerated,faces=sample(v,f,p['surface_samples'],p['seed'])
    matched=np.array_equal(regenerated,a['sample_xyz'])
    if matched:
        anchor_faces=faces[ids]
    else:
        _,distance,anchor_faces=ExactSurface(v,f,128).nearest(centers)
        if np.max(distance)>1e-8*g['geometry']['diagonal_m']:
            raise ValueError('GT curvature anchors are not on the reference surface')
    del regenerated,faces
    excluded=sharp_proximity(a['sharp_edges'],centers,min(radii))
    values,reasons,support=fit_on_mesh(g,v,f,centers,a['sample_normal'][ids],anchor_faces,radii,excluded)
    return dict(curvature_values=values,curvature_valid=reasons=='valid'),dict(
        anchor_face_source='verified_exact_sample_replay' if matched else 'exact_surface_query',
        valid_anchors_by_scale=(reasons=='valid').sum(0).tolist(),
        candidate_anchors=len(ids))


def score_prediction(g,a,pv,pf,pquery,features,cfg):
    from three_d_rsi.numeric_evaluator import normals
    from three_d_rsi.gt.geometry_v2 import sharp_proximity
    validate_protocol(g['protocol'])
    ids=a['curvature_sample_indices'];radii=a['curvature_radii_m']
    points=a['sample_xyz'][ids]
    closest,distance,face=pquery.nearest(points,preserve_face=False,preserve_point=False)
    # Distant anchors are rejected regardless of the closest face or normal.
    # Resolve legacy face ties only where the correspondence can be accepted.
    near=distance<=cfg['surface_relative_tau']*g['geometry']['diagonal_m']
    if near.any():
        closest[near],distance[near],face[near]=pquery.nearest(points[near])
    pn=normals(pv,pf)
    match=(distance<=cfg['surface_relative_tau']*g['geometry']['diagonal_m']) & (np.abs(np.sum(pn[face]*a['sample_normal'][ids],axis=1))>=cfg['curvature_normal_cosine'])
    excluded=~match | sharp_proximity(features['segments'],closest,float(min(radii)))
    values,reasons,support=fit_on_mesh(g,pv,pf,closest,pn[face],face,radii,excluded,refill_config=cfg)
    reference=dict(radii=radii,values=a['curvature_values'],valid=a['curvature_valid'])
    prediction=dict(values=values,valid=reasons=='valid');weights=a['sample_weight'][ids]
    similarity=cfg.get('curvature_similarity')=='reciprocal-error-v1'
    global_=summarize(reference,prediction,weights,np.ones(len(ids),bool),similarity)
    regions=[dict(region_id=int(r),scales=summarize(reference,prediction,weights,a['sample_region'][ids]==r,similarity)) for r in np.unique(a['sample_region'])]
    for j,scale in enumerate(global_):
        scale.update(gt_anchor_pool=len(ids),gt_eligible_fraction=float(reference['valid'][:,j].mean()),
                     paired_fraction_of_anchor_pool=float((reference['valid'][:,j]&prediction['valid'][:,j]).mean()))
    if not reference['valid'].any():status='not_applicable'
    elif any(s['gt_valid_anchors']>s['paired_valid_anchors'] for s in global_):status='partial'
    else:status='computed'
    result=dict(status=status,local_refill=cfg.get('curvature_local_refill'),algorithm=VERSION,support_samples=g['protocol']['curvature_support_samples'],global_=global_,regions=regions)
    if similarity:
        from three_d_rsi.geometry.detail_score import scale_mean,MAPPING
        result.update(score=scale_mean(global_),similarity_mapping=MAPPING,applicable_scales=sum(s['similarity'] is not None for s in global_))
        for row in regions:row['score']=scale_mean(row['scales'])
    return result

# Exact acceleration: preserve the original implementation for equivalence tests.
LegacyLocalSmoothNeighborhood=LocalSmoothNeighborhood
from three_d_rsi.geometry.curvature_neighborhood import BinnedNeighborhood as LocalSmoothNeighborhood
