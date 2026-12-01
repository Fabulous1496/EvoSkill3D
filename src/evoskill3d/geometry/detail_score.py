"""Frozen independent edge/curvature scores and their geometric mean (0..1)."""
import math
import numpy as np

MAPPING='reciprocal-error-v1'
COMBINATION='geometric-mean-gt-edge-fallback-v2'

def no_gt_curvature(curvature):
    scales=curvature.get('global_', [])
    return (curvature.get('status') == 'not_applicable' and curvature.get('score') is None
            and bool(scales) and all(type(s.get('gt_valid_anchors')) is int and s['gt_valid_anchors']==0 for s in scales))

def curvature_similarity(eh,ek,weights,denominator):
    if denominator<=0:return None
    if not (np.isfinite(eh).all() and np.isfinite(ek).all() and np.isfinite(weights).all()):
        raise ValueError('Nonfinite paired curvature measurements')
    if np.any(eh<0) or np.any(ek<0) or np.any(weights<0):
        raise ValueError('Invalid curvature error or weight')
    q=1/(1+eh+np.sqrt(ek))
    return float(np.clip(np.dot(weights,q)/denominator,0,1))

def scale_mean(scales):
    values=[r['similarity'] for r in scales if r.get('similarity') is not None]
    return float(np.mean(values)) if values else None

def combine(edge,curvature):
    e=edge.get('thresholds',[{}])[0].get('fscore') if edge.get('thresholds') else None
    c=curvature.get('score')
    if no_gt_curvature(curvature) and edge.get('status')=='computed' and e is not None:
        if not math.isfinite(e) or not 0<=e<=1:raise ValueError('Invalid edge component')
        return dict(status='computed',score=e,edge_score=e,curvature_score=None,method=COMBINATION,mode='edge_only')
    if e is None or c is None:
        return dict(status='not_applicable' if 'not_applicable' in {edge.get('status'),curvature.get('status')} else 'unavailable',score=None,edge_score=e,curvature_score=c,method=COMBINATION)
    if not all(math.isfinite(x) and 0<=x<=1 for x in [e,c]):raise ValueError('Invalid detail component')
    return dict(status='partial' if curvature.get('status')=='partial' else 'computed',score=math.sqrt(e*c),edge_score=e,curvature_score=c,method=COMBINATION)
