"""Trusted RSI scorer: isolate submission extraction, then use the frozen release CLI."""
import argparse,json,time
from pathlib import Path
from three_d_rsi.common import save
from three_d_rsi.gt.reader import load
from three_d_rsi.numeric_evaluator import default_config
from three_d_rsi.release_cli import evaluate_mesh
from three_d_rsi.evaluation_sandbox import extract_prediction
from three_d_rsi.render_profiles import ReferenceRenderProfileError
from three_d_rsi.resource_budget import GEOMETRY_SECONDS, RENDER_SECONDS, MEMORY_GIB, receipt as budget_receipt


def score(gt,prediction,out,config,semantics,device,with_curvature=True,*,geometry_timeout=GEOMETRY_SECONDS,render_timeout=RENDER_SECONDS,memory_gb=MEMORY_GIB):
    if any(type(x) is not int or x<1 for x in [geometry_timeout,render_timeout,memory_gb]):raise ValueError('Invalid evaluation resource budget')
    start=time.monotonic();gt=Path(gt).resolve();out=Path(out).resolve()
    if out.exists() or out.is_relative_to(gt.parent):raise ValueError('Use a fresh score output outside the task')
    g,a=load(gt)
    frozen=json.loads(Path(config).read_text())
    if frozen!=default_config(g):raise ValueError('Frozen evaluator differs from the installed release protocol')
    out.mkdir(parents=True,mode=0o700)
    render=bool(set(semantics)&{'dinov2'})
    save(out/'resource_budget.json',dict(geometry_cpu_and_wall_seconds=geometry_timeout,render_cpu_and_wall_seconds=render_timeout,sandbox_memory_gib=memory_gb))
    try:
        extraction=extract_prediction(prediction,out/'prediction',timeout=render_timeout if render else geometry_timeout,memory_gb=memory_gb,
            cameras=gt.parent/'public/cameras.json' if render else None,
            align_center_m=(a['vertices_m'].min(0)+a['vertices_m'].max(0))/2 if render else None)
    except ReferenceRenderProfileError as exc:
        extraction=dict(status='reference_config_error',error=dict(type=type(exc).__name__,message=str(exc)))
    except ValueError as exc:
        extraction=dict(status='invalid_prediction',error=dict(type=type(exc).__name__,message=str(exc)))
    if extraction['status']=='computed':
        result=evaluate_mesh(gt,out/'prediction/prediction_mesh.npz',
            out/'prediction/renders' if render else None,semantics,device,out/'scores.json',with_curvature)
    else:
        status='evaluator_error' if extraction['status'] in {'reference_config_error','bootstrap_error'} else 'invalid_prediction'
        result=dict(schema_version=frozen['schema_version'],protocol=frozen['schema_version'],status=status,
                    calibration_status=frozen['calibration_status'],geometry={},semantic={},requested_semantics=list(semantics))
        result['applicability']=dict(surface=True,dimensions=True,sharp_edges=bool(len(a['sharp_edges'])),
            curvature=bool(a['curvature_valid'].any()),uni3d=True,dinov2=True)
    retryable=extraction['status'] in {'reference_config_error','bootstrap_error'}
    if 'metrics' not in result:
        from three_d_rsi.metrics import public_report
        result['applicability']['detail_combined']=bool(len(a['sharp_edges']))
        result=public_report(result)
    diagnostics=out/'scores.diagnostics.json'
    if diagnostics.exists():
        raw=json.loads(diagnostics.read_text())
        retryable=retryable or any(raw.get('semantic',{}).get(k,{}).get('status')!='computed' for k in semantics)
    save(out/'extraction.json',extraction)
    save(out/'retryable.json',dict(retryable=retryable))
    # Budget exhaustion is deterministic at the same budget: diagnose it, do not
    # repeatedly rerun it as a transient infrastructure error or blame Actor code.
    result['evaluation_diagnostics']=dict(stage=extraction.get('phase'),
        status=extraction['status'], termination_reason=extraction.get('termination_reason'),
        failure_origin='evaluator_resource_limit' if extraction.get('termination_reason') in
        {'cpu_limit','wall_limit','memory_limit','process_limit','thread_limit','file_size_limit'}
        else 'evaluator' if extraction['status'] in {'reference_config_error','bootstrap_error'}
        else 'prediction_or_evaluator' if extraction['status']!='computed' else None,
        resources=extraction.get('resources'))
    result['evaluation_seconds']=time.monotonic()-start
    save(out/'scores.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt',required=True);p.add_argument('--pred',required=True);p.add_argument('--out',required=True)
    p.add_argument('--config',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--semantics',nargs='*',choices=['uni3d','dinov2'],default=[])
    p.add_argument('--skip-curvature',action='store_true')
    p.add_argument('--geometry-timeout',type=int,default=GEOMETRY_SECONDS)
    p.add_argument('--render-timeout',type=int,default=RENDER_SECONDS)
    p.add_argument('--sandbox-memory-gb',type=int,default=MEMORY_GIB)
    a=p.parse_args();score(a.gt,a.pred,a.out,a.config,a.semantics,a.device,not a.skip_curvature,geometry_timeout=a.geometry_timeout,render_timeout=a.render_timeout,memory_gb=a.sandbox_memory_gb)

if __name__=='__main__':main()
