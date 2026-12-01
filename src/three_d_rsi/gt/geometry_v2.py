"""Fixed-budget development geometry cache; exact original surface is unchanged."""
import numpy as np
from scipy.spatial import cKDTree
from three_d_rsi.geometry.surface_sampling import areas, sample
from three_d_rsi.geometry.detail_metrics import sharp_features, EdgeIndex


def sharp_proximity(segments,points,tau,max_points=300000):
    """Exact segment threshold queries with separate length-scale bounds.

    A single unusually long segment must not inflate the candidate radius for
    every short edge. Buckets affect only the search index, not the features,
    query samples, threshold, or final point-to-segment distance decision.
    """
    hits=np.zeros(len(points),bool)
    if not len(segments):return hits
    lengths=np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
    bins=np.floor(np.log2(np.maximum(lengths/tau,np.finfo(float).tiny))).astype(int)
    keys,counts=np.unique(bins,return_counts=True)
    for key,count in sorted(zip(keys,counts),key=lambda item:-item[1]):
        ids=np.flatnonzero(~hits)
        if not len(ids):break
        budget=max(int(count),int(max_points*count/len(segments)))
        index=EdgeIndex(segments[bins==key],tau,max_points=budget)
        hits[ids]=index.coverage(points[ids],[tau])[0]
    return hits


def detail_cache(v,f,xyz,face,D,p):
    tri=v[f[face]];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None]
    tree=cKDTree(xyz);radii=np.asarray(p['curvature_relative_radii'])*D
    strength=np.zeros(len(xyz));hstar=np.full(len(xyz),np.nan);reliable=np.zeros(len(xyz),bool)
    # Area-uniform probe neighborhood, never source vertex density.
    for start in range(0,len(xyz),2048):
        x=xyz[start:start+2048];dist,idx=tree.query(x,k=p['normal_neighbors'],workers=1)
        dots=np.abs(np.einsum('ijk,ik->ij',normal[idx],normal[start:start+len(x)]))
        for radius in radii:
            mask=dist<=radius;valid=mask.sum(1)>=p['minimum_neighbors']
            variation=np.sum((1-dots)*mask,axis=1)/np.maximum(mask.sum(1),1)
            sl=slice(start,start+len(x));strength[sl]=np.maximum(strength[sl],np.where(valid,variation,0))
            new=valid & ~reliable[sl];hstar[sl][new]=radius;reliable[sl]|=valid
    features=sharp_features({'vertices':v,'faces':f},D,p['sharp_angle_degrees'],p['analysis_weld_relative'])
    near_sharp=sharp_proximity(features['segments'],xyz,radii[0])
    strength=np.maximum(strength,near_sharp.astype(float));hstar[near_sharp]=radii[0];reliable[near_sharp]=True
    anchors=np.sort(np.random.default_rng(p['seed']+1).choice(len(xyz),p['curvature_anchors'],replace=False))
    values=np.full((len(anchors),len(radii),2),np.nan);valid=np.zeros((len(anchors),len(radii)),bool)
    support=np.zeros(valid.shape,np.int32);residual=np.full(valid.shape,np.nan)
    for ai,index in enumerate(anchors):
        n=normal[index];axis=np.eye(3)[np.argmin(np.abs(n))];u=np.cross(n,axis);u/=np.linalg.norm(u);w=np.cross(n,u)
        for ri,radius in enumerate(radii):
            neighbors=np.asarray(tree.query_ball_point(xyz[index],radius),int)
            # Avoid fitting across folds, disconnected opposing layers or a sharp edge.
            if len(neighbors)<p['minimum_neighbors'] or near_sharp[index]:continue
            if len(neighbors)>256:
                order=np.argsort(np.linalg.norm(xyz[neighbors]-xyz[index],axis=1),kind='stable');neighbors=neighbors[order[np.linspace(0,len(order)-1,256,dtype=int)]]
            support[ai,ri]=len(neighbors)
            if np.mean(normal[neighbors]@n)<.9:continue
            delta=(xyz[neighbors]-xyz[index])/radius;x=delta@u;y=delta@w;z=delta@n
            design=np.column_stack((x*x/2,x*y,y*y/2,x,y,np.ones(len(x))))
            coef,_,rank,sing=np.linalg.lstsq(design,z,rcond=None)
            error=float(np.sqrt(np.mean((design@coef-z)**2)));residual[ai,ri]=error
            if rank<6 or sing[-1]<=0 or sing[0]/sing[-1]>p['curvature_condition_max'] or error>p['curvature_residual_relative_max']:continue
            a,b,c,dx,dy,_=coef;den=1+dx*dx+dy*dy
            values[ai,ri]=[((1+dy*dy)*a-2*dx*dy*b+(1+dx*dx)*c)/(2*den**1.5)/radius,(a*c-b*b)/(den*den*radius*radius)]
            valid[ai,ri]=True
    return dict(sample_normal=normal,sample_detail_strength=strength,sample_hstar_m=hstar,sample_detail_valid=reliable,
                curvature_sample_indices=anchors,curvature_radii_m=radii,curvature_values=values,curvature_valid=valid,
                curvature_support=support,curvature_residual_relative=residual,sharp_edges=features['segments'],sharp_lengths_m=features['lengths']),dict(
                algorithm=p['detail_algorithm'],sharp=features['diagnostics'],reliable_scale_area_fraction=float(reliable.mean()),
                curvature_valid_fraction_by_radius=valid.mean(0).tolist(),curvature_columns=['H_m^-1','K_m^-2'],
                normal_policy='world triangle cross product, reflected winding corrected; fit rejects inconsistent local normals',
                unresolved_scale_area_fraction=float((~reliable).mean()))


def partition(xyz,weights,detail,D,p):
    s=detail['sample_detail_strength'];h=detail['sample_hstar_m'];ok=detail['sample_detail_valid']
    mass=weights/D**2+p['beta']*weights*np.where(ok,s/np.where(ok,h,1)**2,0)
    nodes=[];sets=[];status=[]
    def add(ids):
        nodes.append([-1,-1,-1,np.nan]);sets.append(ids);status.append('open');return len(nodes)-1
    add(np.arange(len(xyz)));leaves={0};total=weights.sum()
    while True:
        todo=[i for i in leaves if status[i]=='open']
        if not todo:break
        node=max(todo,key=lambda i:(mass[sets[i]].sum(),-i));ids=sets[node];q=mass[ids].sum()
        if q<=p['Q_max']:status[node]='burden_satisfied' if np.all(ok[ids]) else 'unresolved_missing_scale';continue
        if len(leaves)>=p['K_cap']:status[node]='resource_limited';continue
        best=None;den=np.sum(weights[ids]*s[ids])
        for axis in range(3):
            coordinate_tol=64*np.finfo(np.float64).eps*D
            if np.ptp(xyz[ids,axis])<=coordinate_tol:continue
            order=np.argsort(xyz[ids,axis],kind='stable');sorted_ids=ids[order];cumulative=np.cumsum(mass[sorted_ids])
            for quantile in p['split_quantiles']:
                pos=min(len(ids)-2,int(np.searchsorted(cumulative,quantile*q)))
                coordinates=xyz[sorted_ids,axis];after=int(np.searchsorted(coordinates,coordinates[pos]+coordinate_tol,side='right'))
                if after<len(ids):cut=(coordinates[pos]+coordinates[after])/2
                else:
                    before=int(np.searchsorted(coordinates,coordinates[pos]-coordinate_tol,side='left'))-1
                    if before<0:continue
                    cut=(coordinates[before]+coordinates[pos])/2
                left=ids[xyz[ids,axis]<cut];right=ids[xyz[ids,axis]>=cut]
                if min(len(left),len(right))<p['minimum_region_samples']:continue
                if min(weights[left].sum(),weights[right].sum())<total*p['minimum_region_area_fraction']:continue
                if min(mass[left].sum(),mass[right].sum())<q*p['minimum_child_burden_fraction']:continue
                band=ok[ids] & (np.abs(xyz[ids,axis]-cut)<np.nan_to_num(h[ids]))
                cost=float(np.sum(weights[ids][band]*s[ids][band])/den) if den>0 else 0.
                candidate=(cost,axis,float(cut))
                if cost<=p['B_max'] and (best is None or candidate<best[0]):best=(candidate,left,right)
        if best is None:status[node]='unresolved_no_valid_cut';continue
        (cost,axis,cut),left,right=best;l=add(left);r=add(right);nodes[node]=[l,r,axis,cut]
        leaves.remove(node);leaves.update((l,r));status[node]='split'
    leaf_ids=sorted(leaves);label=np.empty(len(xyz),np.int32)
    descriptions=[]
    for region,node in enumerate(leaf_ids):
        ids=sets[node];label[ids]=region
        descriptions.append(dict(region_id=region,node_id=node,Q_estimate=float(mass[ids].sum()),Q_status='estimated' if np.all(ok[ids]) else 'lower_bound_missing_scale',stop_reason=status[node],sample_count=len(ids),
                                 unresolved_scale_fraction=float(np.mean(~ok[ids])),area_estimate_m2=float(weights[ids].sum())))
    return np.asarray(nodes,np.float64),np.asarray(leaf_ids,np.int32),label,descriptions


def route(points,tree,leaves):
    result=np.zeros(len(points),np.int32);lookup={node:i for i,node in enumerate(leaves)}
    def go(ids,node):
        if node in lookup:result[ids]=lookup[node];return
        l,r,axis,cut=tree[node];mask=points[ids,int(axis)]<cut
        go(ids[mask],int(l));go(ids[~mask],int(r))
    go(np.arange(len(points)),0);return result


def fragments(v,f,tree,leaves):
    """Uncut faces use compact face_region; only crossing faces get barycentric fragments."""
    labels=route(v,tree,leaves)[f];same=np.all(labels==labels[:,:1],axis=1)
    face_region=np.where(same,labels[:,0],-1).astype(np.int32);cross=np.flatnonzero(~same)
    frag_face=[];frag_bary=[];frag_region=[];lookup={int(node):i for i,node in enumerate(leaves)}
    def clip(poly,axis,cut,left,original):
        signed=poly@(original[:,axis]-cut);inside=signed<0 if left else signed>=0;output=[]
        for i in range(len(poly)):
            j=(i+1)%len(poly)
            if inside[i]:output.append(poly[i])
            if inside[i]!=inside[j]:
                t=-signed[i]/(signed[j]-signed[i]);output.append(poly[i]+t*(poly[j]-poly[i]))
        return np.asarray(output)
    def go(poly,node,face,original):
        if len(poly)<3:return
        if node in lookup:
            for k in range(1,len(poly)-1):
                bary=np.array([poly[0],poly[k],poly[k+1]])
                xyz=bary@original
                if np.linalg.norm(np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]))>0:
                    frag_face.append(face);frag_bary.append(bary);frag_region.append(lookup[node])
            return
        l,r,axis,cut=tree[node];axis=int(axis);coordinates=poly@(original[:,axis]-cut)
        if coordinates.max()<0:go(poly,int(l),face,original)
        elif coordinates.min()>=0:go(poly,int(r),face,original)
        else:
            go(clip(poly,axis,cut,True,original),int(l),face,original)
            go(clip(poly,axis,cut,False,original),int(r),face,original)
    for face in cross:go(np.eye(3),0,int(face),v[f[face]])
    ff=np.asarray(frag_face,np.int64);fb=np.asarray(frag_bary,np.float64).reshape(-1,3,3);fr=np.asarray(frag_region,np.int32)
    area=np.bincount(face_region[same],weights=areas(v,f[same]),minlength=len(leaves)).astype(np.float64)
    if len(ff):
        xyz=np.einsum('nij,njk->nik',fb,v[f[ff]]);fa=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
        area+=np.bincount(fr,weights=fa,minlength=len(leaves))
    return dict(face_region=face_region,fragment_face=ff,fragment_barycentric=fb,fragment_region=fr,region_area_m2=area)


def build_geometry(v,f,p):
    weights=areas(v,f);D=float(np.linalg.norm(np.ptp(v,axis=0)))
    xyz,face=sample(v,f,p['surface_samples'],p['seed'],weights);sw=np.full(len(xyz),weights.sum()/len(xyz))
    details,detail_meta=detail_cache(v,f,xyz,face,D,p)
    tree,leaves,regions,region_meta=partition(xyz,sw,details,D,p)
    pieces=fragments(v,f,tree,leaves)
    if not np.isclose(pieces['region_area_m2'].sum(),weights.sum(),rtol=1e-9,atol=weights.sum()*1e-12):raise ValueError('Region area conservation failed')
    arrays=dict(vertices_m=v,triangles=f,sample_xyz=xyz,sample_face=face,sample_region=regions,sample_weight=sw,
                sample_face_probability=weights[face]/weights.sum(),region_tree=tree,region_leaf_nodes=leaves,**details,**pieces)
    return arrays,dict(diagonal_m=D,area_m2=float(weights.sum()),bounds_m=[v.min(0).tolist(),v.max(0).tolist()],dimensions_m=np.ptp(v,axis=0).tolist(),
                       detail=detail_meta,regions=region_meta,region_count=len(leaves),sampling='area_uniform_iid; constant area/N integration weight; fixed total budget',
                       region_area_conservation_relative_error=float(abs(pieces['region_area_m2'].sum()-weights.sum())/weights.sum()))
