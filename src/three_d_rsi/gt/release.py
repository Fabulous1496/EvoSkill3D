"""Minimal, versioned evaluation GT. Build/audit evidence lives outside this format."""
import json
from pathlib import Path
import numpy as np

SCHEMA = 'rsi-gt-1.1'
SCHEMAS = {SCHEMA}
ARRAYS = frozenset('''vertices_m triangles sample_xyz sample_normal sample_weight
sample_region region_tree region_leaf_nodes face_region fragment_face
fragment_barycentric fragment_region sharp_edges sharp_lengths_m
curvature_sample_indices curvature_radii_m curvature_values curvature_valid
face_entity entity_centroids_m relation_pairs feature_uni3d feature_siglip2
feature_dinov2'''.split())
PROTOCOL_KEYS = ('surface_samples', 'seed', 'sharp_angle_degrees',
                 'analysis_weld_relative', 'minimum_neighbors',
                 'curvature_condition_max', 'curvature_residual_relative_max')


def validate(g, a):
    """Runtime structural checks, with no validation records embedded in GT."""
    if g.get('schema_version') not in SCHEMAS or g.get('unit') != 'm':
        raise ValueError('Unsupported release GT schema or units')
    if g['schema_version']=='rsi-gt-1.1':
        from three_d_rsi.geometry.curvature import validate_protocol
        validate_protocol(g['protocol'])
    elif 'curvature_algorithm' in g['protocol']:
        raise ValueError('Curvature algorithm requires versioned rsi-gt-1.1 GT')
    if set(a) != ARRAYS:
        raise ValueError('Release GT arrays differ from the versioned contract')
    if any(x.dtype.hasobject for x in a.values()):
        raise ValueError('Object arrays are not supported')
    v, f = a['vertices_m'], a['triangles']
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError('Invalid reference vertices')
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in 'iu' or not len(f):
        raise ValueError('Invalid reference triangles')
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError('Invalid reference triangle indices')
    n = g['protocol']['surface_samples']; k = g['entities']['count']
    if a['sample_xyz'].shape != (n, 3) or a['sample_normal'].shape != (n, 3):
        raise ValueError('Invalid surface sample dimensions')
    if a['sample_weight'].shape != (n,) or a['sample_region'].shape != (n,):
        raise ValueError('Invalid surface sample attributes')
    if a['face_entity'].shape != (len(f),) or a['entity_centroids_m'].shape != (k, 3):
        raise ValueError('Invalid entity attributes')
    if a['relation_pairs'].shape != (k * (k - 1) // 2, 2):
        raise ValueError('Invalid fixed relation denominator')
    ids=a['curvature_sample_indices'];radii=a['curvature_radii_m']
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=n) or len(np.unique(ids))!=len(ids):
        raise ValueError('Invalid curvature anchor indices')
    if radii.ndim!=1 or not np.isfinite(radii).all() or np.any(radii<=0) or a['curvature_values'].shape!=(len(ids),len(radii),2):
        raise ValueError('Invalid curvature anchor/radius dimensions')
    profile=g['protocol'].get('curvature_anchor_profile')
    if profile is not None and (profile!='fixed-subset-2048-v1' or len(ids)!=2048 or g['protocol'].get('curvature_anchor_count')!=2048):
        raise ValueError('Unsupported curvature anchor profile')
    if a['curvature_valid'].shape != a['curvature_values'].shape[:2]:
        raise ValueError('Invalid curvature mask')
    if not np.isfinite(a['curvature_values'][a['curvature_valid']]).all():
        raise ValueError('Invalid valid curvature values')
    for key in ('sample_xyz', 'sample_normal', 'sample_weight', 'entity_centroids_m'):
        if not np.isfinite(a[key]).all():
            raise ValueError('Nonfinite reference array: ' + key)
    for name in ('uni3d', 'siglip2', 'dinov2'):
        feature = a['feature_' + name]
        if not np.isfinite(feature).all() or np.any(np.linalg.norm(feature, axis=-1) < 1e-8):
            raise ValueError('Invalid reference embedding: ' + name)
        if name != 'uni3d' and len(feature) != len(g['features'][name]['camera_ids']):
            raise ValueError('Reference embedding/view count mismatch')
    return True
