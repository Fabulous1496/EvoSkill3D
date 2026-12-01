"""Per-metric finite means, preserving zero local Detail and missing coverage."""
from collections import Counter
import math
from pathlib import Path
from three_d_rsi.metrics import finite, values, local_surface_f1, regional_feedback
from three_d_rsi.rsi.store import read


def local_detail(score):
    if score.get('applicability', {}).get('detail_score') is False:
        return None
    rows = [r for r in regional_feedback(score) if finite(r.get('area_weight')) and r['area_weight'] > 0]
    valid = [r for r in rows if finite(r.get('detail_score'))]
    weight = math.fsum(r['area_weight'] for r in valid)
    return math.fsum(r['area_weight'] * r['detail_score'] for r in valid) / weight if weight else None


def means(scores):
    rows = [{**values(s), 'local_surface_f1':local_surface_f1(s), 'local_detail':local_detail(s)}
            for s in scores if s.get('status') == 'computed']
    metrics = {}
    for key in ('surface_f1','local_surface_f1','detail_score','local_detail',
                'normalized_chamfer','scale_error','uni3d','dinov2'):
        valid = [r[key] for r in rows if finite(r.get(key))]
        metrics[key] = dict(mean=math.fsum(valid)/len(valid) if valid else None, count=len(valid))
    return dict(count=len(scores), statuses=dict(Counter(s['status'] for s in scores)), metrics=metrics)


def summarize(state):
    state = Path(state)
    baseline = list((state / 'tasks').glob('*/result.json'))
    if baseline or (state / 'manifest.json').exists() and not (state / 'exports').exists():
        manifest = read(state / 'manifest.json')
        expected = len(manifest['tasks'])
        scores = [read(p) for p in sorted(baseline)]
        return dict(expected=expected, completed=len(scores), pending=expected-len(scores), **means(scores))
    groups = {}
    for stage in sorted((state / 'evaluations').glob('*/*/*')):
        if not (stage / 'stage.json').is_file(): continue
        scores = []
        for folder in sorted((stage / 'runs').glob('*/episode_0000')):
            record = folder / 'round_001/round.json'
            episode = folder / 'episode.json'
            if record.exists(): scores.append(read(record)['scores'])
            elif episode.exists(): scores.append(dict(status=read(episode)['status'],metrics={}))
        mode = stage.parent.name
        groups.setdefault(mode, []).extend(scores)
    return {mode:means(scores) for mode,scores in groups.items()}
