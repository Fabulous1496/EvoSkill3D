"""Portable release evaluator: evaluated world meshes plus fixed-camera RGB."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from three_d_rsi.common import save
from three_d_rsi.gt.reader import load
from three_d_rsi.numeric_evaluator import evaluate_arrays, default_config, aggregate_six


def evaluate_mesh(gt, prediction, renders, semantics, device, output, with_curvature=True):
    if not set(semantics) <= {'uni3d', 'dinov2'}:
        raise ValueError('Only Uni3D and DINOv2 are supported')
    start = time.monotonic()
    g, a = load(gt)
    if g.get('schema_version') not in {'rsi-gt-1.1'}:
        raise ValueError('This entry point requires release GT')
    if Path(output).exists():
        raise ValueError('Use a new score output path')
    try:
        with np.load(prediction, allow_pickle=False) as z:
            v, f = z['vertices'], z['faces']
        result = evaluate_arrays(g, a, v, f, default_config(g), with_curvature)
    except Exception as exc:
        result = dict(status='failed', error=dict(type=type(exc).__name__, message=str(exc)),
                      geometry={}, semantic={})
    from three_d_rsi.numeric_semantics import uni3d_score, image_scores
    for name in semantics:
        try:
            if name == 'uni3d':
                if result['status']=='failed':
                    result['semantic'][name] = dict(status='invalid_prediction', score=None)
                    continue
                result['semantic'][name] = uni3d_score(g, a, v, f, device)
            else:
                if renders is None:
                    raise ValueError('Image semantics require --renders with paired cameras.json and RGB')
                result['semantic'][name] = image_scores(Path(gt).parent/'public', renders, name, device,
                                                        a['feature_'+name], g['features'][name])
        except Exception as exc:
            result['semantic'][name] = dict(status='failed', score=None,
                error=dict(type=type(exc).__name__, message=str(exc)))
    if result['status']=='computed' and any(result['semantic'][name]['status']!='computed' for name in semantics):
        result['status']='partial'
    result['protocol'] = default_config(g)['schema_version']
    result['requested_semantics'] = list(semantics)
    result['applicability'] = dict(surface=True, dimensions=True,
        sharp_edges=bool(len(a['sharp_edges'])), curvature=bool(a['curvature_valid'].any()),
        uni3d=True, dinov2=True)
    if default_config(g).get('detail_combination'):
        result['applicability']['detail_combined']=bool(len(a['sharp_edges']))
    result['evaluation_seconds'] = time.monotonic()-start
    from three_d_rsi.metrics import public_report
    save(Path(output).with_suffix('.diagnostics.json'), result)
    result=public_report(result)
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('--gt', required=True, type=Path)
    p.add_argument('--prediction', required=True, type=Path, help='NPZ containing vertices [V,3] in meters and faces [F,3]')
    p.add_argument('--renders', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--semantics', nargs='*', choices=['uni3d','dinov2'], default=['uni3d','dinov2'])
    p.add_argument('--skip-curvature', action='store_true', help='Diagnostic only; not a full six-metric run')
    p = sub.add_parser('aggregate')
    p.add_argument('scores', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'evaluate':
        r = evaluate_mesh(args.gt, args.prediction, args.renders, args.semantics, args.device, args.output, not args.skip_curvature)
        print(json.dumps(dict(status=r['status'], output=str(args.output))))
    else:
        if args.output.exists():raise ValueError('Use a new aggregate output path')
        save(args.output, aggregate_six([json.loads(p.read_text()) for p in args.scores]))


if __name__ == '__main__':main()
