"""Canonical six scalar metrics; detailed measurements stay in diagnostics."""
import math
from collections import Counter

NAMES=('surface_f1','normalized_chamfer','detail_score','scale_error','uni3d','dinov2')
FEEDBACK_SCHEMA='six-regional-spatial-2'
CHANNELS=dict(zip(NAMES,('surface','surface','detail_combined','dimensions','uni3d','dinov2')))
def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def values(report):
    if 'metrics' in report:
        return {k:float(report['metrics'][k]) if finite(report['metrics'].get(k)) else None for k in NAMES}
    g=report.get('geometry',{});s=g.get('surface',{}).get('global_',{})
    axes=[r.get('absolute_relative_error') for r in g.get('dimensions',{}).get('axes',[])]
    axes=[x for x in axes if finite(x)]
    raw=dict(surface_f1=s.get('f1'),normalized_chamfer=s.get('normalized_chamfer'),
        detail_score=g.get('detail',{}).get('combined',{}).get('score'),
        scale_error=sum(axes)/len(axes) if axes else None,
        **{k:report.get('semantic',{}).get(k,{}).get('score') for k in ('uni3d','dinov2')})
    return {k:float(v) if finite(v) else None for k,v in raw.items()}

def local_surface_f1(report):
    """GT-area weighted regional F1, using each region's recorded 1% tolerance."""
    if 'auxiliary_metrics' in report:
        value=report['auxiliary_metrics'].get('local_surface_f1')
        return float(value) if finite(value) and 0<=value<=1 else None
    rows=report.get('geometry',{}).get('surface',{}).get('regions',[])
    if not rows:return None
    weighted=denominator=0.
    for row in rows:
        weight=row.get('gt_area_fraction');value=row.get('f1')
        if not finite(weight) or weight<0:return None
        if weight>0:
            if not finite(value) or not 0<=value<=1:return None
            weighted+=weight*value;denominator+=weight
    return weighted/denominator if denominator>0 else None

def clean_location(value):
    """Allow only finite normalized regional boxes, not arbitrary GT payloads."""
    if not isinstance(value,dict) or value.get('frame')!='gt_bbox_center_over_diagonal':return None
    fields=('center','bbox_min','bbox_max')
    if any(not isinstance(value.get(k),(list,tuple)) or len(value[k])!=3 or
           any(not finite(x) or abs(x)>.500001 for x in value[k]) for k in fields):return None
    if any(value['bbox_min'][i]>value['bbox_max'][i] or
           abs(value['center'][i]-(value['bbox_min'][i]+value['bbox_max'][i])/2)>1e-9 for i in range(3)):return None
    return dict(frame=value['frame'],**{k:[float(x) for x in value[k]] for k in fields})

def regional_feedback(report):
    """Stable IDs, quality and authorized normalized spatial localization."""
    fields=('area_weight','surface_f1','edge_f1','curvature_score','detail_score')
    if 'regional_feedback' in report:
        rows=report['regional_feedback']
    else:
        geometry=report.get('geometry',{});detail=geometry.get('detail',{})
        from .geometry.detail_score import no_gt_curvature
        edge_only=no_gt_curvature(detail.get('curvature',{}))
        edges={row['region_id']:row for row in detail.get('sharp_edges',{}).get('regions',[])}
        curves={row['region_id']:row for row in detail.get('curvature',{}).get('regions',[])}
        rows=[]
        for row in geometry.get('surface',{}).get('regions',[]):
            rid=row.get('region_id')
            if type(rid) is not int:continue
            edge=edges.get(rid,{}).get('f1');curve=curves.get(rid,{}).get('score')
            combined=math.sqrt(edge*curve) if finite(edge) and finite(curve) and 0<=edge<=1 and 0<=curve<=1 else None
            if edge_only and finite(edge) and 0<=edge<=1:combined=edge
            rows.append(dict(region_id=rid,area_weight=row.get('gt_area_fraction'),surface_f1=row.get('f1'),
                edge_f1=edge,curvature_score=curve,detail_score=combined,location=row.get('location')))
    output=[]
    for row in rows:
        if not isinstance(row,dict) or type(row.get('region_id')) is not int:continue
        output.append(dict(region_id=row['region_id'],location=clean_location(row.get('location')),
            **{k:float(row[k]) if finite(row.get(k)) and 0<=row[k]<=1 else None for k in fields}))
    return sorted(output,key=lambda row:row['region_id'])

def public_report(raw):
    successful=raw.get('status') in {'computed','partial'}
    # Coverage gaps are scored, not execution failures. Requested encoder failures are failures.
    if any(raw.get('semantic',{}).get(k,{}).get('status')!='computed'
           for k in raw.get('requested_semantics',[]) if k in ('uni3d','dinov2')):
        successful=False
    return dict(schema_version='six-scalars-1',feedback_schema=FEEDBACK_SCHEMA,protocol=raw.get('protocol',raw.get('schema_version')),
        status='computed' if successful else 'fail',metrics=values(raw),
        auxiliary_metrics=dict(local_surface_f1=local_surface_f1(raw)),
        regional_feedback=regional_feedback(raw),
        applicability={k:raw.get('applicability',{}).get(k,raw.get('applicability',{}).get(CHANNELS[k])) for k in NAMES},
        evaluation_seconds=raw.get('evaluation_seconds'))

def aggregate(reports):
    versions={r.get('protocol',r.get('schema_version')) for r in reports}-{None}
    if len(versions)>1:raise ValueError('Cannot aggregate scores from different evaluator protocols')
    scores=[{**values(r),'local_surface_f1':local_surface_f1(r)} for r in reports];metrics={}
    for k in (*NAMES,'local_surface_f1'):
        channel=CHANNELS.get(k,'surface')
        ap=[r.get('applicability',{}).get(k,r.get('applicability',{}).get(channel,r.get('applicability',{}).get('surface_f1') if k=='local_surface_f1' else None)) for r in reports]
        valid=[s[k] for s,a in zip(scores,ap) if a is not False and finite(s[k])]
        applicable=sum(a is True for a in ap)
        valid_ap=sum(a is True and finite(s[k]) for s,a in zip(scores,ap))
        metrics[k]=dict(mean=sum(valid)/len(valid) if valid else None,count=len(valid),attempted=len(reports),
            valid_rate=len(valid)/len(reports) if reports else None,applicable=applicable,
            not_applicable=sum(a is False for a in ap),unknown_applicability=sum(a is None for a in ap),
            applicable_valid_rate=valid_ap/applicable if applicable else None)
    times=[r.get('evaluation_seconds') for r in reports];known=[x for x in times if finite(x)]
    auxiliary={'local_surface_f1':metrics.pop('local_surface_f1')}
    return dict(attempted=len(reports),metrics=metrics,auxiliary_metrics=auxiliary,
        attempt_status_counts=dict(Counter(public_report(r)['status'] if 'metrics' not in r else r['status'] for r in reports)),
        evaluation_time=dict(seconds=sum(known) if known else None,reported_attempts=len(known),missing_attempts=len(reports)-len(known)))
