"""Synthetic entity identities for analytic controls, never production annotations."""
import numpy as np
from three_d_rsi.geometry.surface_sampling import areas

def commit_entities(vertices,faces,owner,metadata,proposal):
    weights=areas(vertices,faces);centers=[];assignment=np.full(len(faces),-1,np.int32)
    for i,p in enumerate(proposal['entities']):
        ids=np.flatnonzero(np.isin(owner,p['source_ids']));assignment[ids]=i
        centers.append(np.average(vertices[faces[ids]].mean(1),weights=weights[ids],axis=0))
    k=len(centers)
    return dict(face_entity=assignment,entity_centroids_m=np.asarray(centers),
        relation_pairs=np.array([(i,j) for i in range(k) for j in range(i+1,k)],np.int32).reshape(-1,2)),dict(
        count=k,relation_status='applicable' if k>1 else 'not_applicable_single_entity')
