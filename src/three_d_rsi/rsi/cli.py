"""Experimental RSI controller: train three rounds; held-out tasks never learn."""
import argparse,json,os
from pathlib import Path
from three_d_rsi.common import PROJECT
from three_d_rsi.data import load_tasks
from .adapters import ChatAdapter,ReplayAdapter
from .boundaries import validate_manifest
from .registry import Registry,retrieve
from .runtime import Controller
from .store import read,write_new


def dataset_manifest(root,splits=('train','test'),category='all',ids=None):
    root=Path(root).resolve();tasks=[];wanted=set(ids) if ids else None
    for split in splits:
        for row in load_tasks(root,category,split):
            if wanted is not None and row['id'] not in wanted:continue
            task=(root/row['task_path']).resolve()
            if not task.is_relative_to(root):raise ValueError('Task path escapes dataset')
            tasks.append(dict(task_id=row['id'],family=row['family'],split=split,public=str(task/'public'),gt=str(task/'private')))
    if wanted is not None and {t['task_id'] for t in tasks}!=wanted:raise ValueError('Some task IDs are outside the selected splits/category')
    if not tasks:raise ValueError('No selected tasks')
    return validate_manifest(dict(schema_version='rsi-tasks-0.1',tasks=tasks))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    manifest=sub.add_parser('manifest',help='Generate a controller-only manifest from the HF index')
    manifest.add_argument('--dataset',type=Path,required=True);manifest.add_argument('--output',type=Path,required=True)
    manifest.add_argument('--split',nargs='+',choices=['train','test'],default=['train','test'])
    manifest.add_argument('--category',choices=['all','s1','s2','s3','s4','s5','hardset'],default='all')
    manifest.add_argument('--task-id',action='append')
    doctor=sub.add_parser('doctor',help='Check deployment paths without executing model code')
    doctor.add_argument('--runtime',type=Path,required=True)
    for name in ['init','inspect','run']:
        q=sub.add_parser(name);q.add_argument('--state',type=Path,required=True)
        if name=='inspect':
            q.add_argument('--query',action='append');q.add_argument('--bundle')
            q.add_argument('--config',type=Path,help='Apply the same skill_access policy as a run')
        if name=='run':
            q.add_argument('--manifest',type=Path,required=True);q.add_argument('--run-id',required=True)
            q.add_argument('--runtime',type=Path,required=True);q.add_argument('--config',type=Path,default=PROJECT/'configs/rsi.training.json')
            q.add_argument('--replay',type=Path);q.add_argument('--base-url');q.add_argument('--model')
            q.add_argument('--api-proxy',help='Explicit API proxy (SDK ignores proxy environment)')
            q.add_argument('--api-format',choices=['responses','chat-completions'],default='responses')
            q.add_argument('--reasoning-effort',choices=['none','low','medium','high','xhigh','max'],default='low')
            q.add_argument('--thinking',choices=['enabled','disabled'])
            q.add_argument('--skip-scoring',action='store_true',help='Generate and execute test tasks without scoring')
            q.add_argument('--task-concurrency',type=int,choices=range(1,11),default=1)
            q.add_argument('--resume-failed',action='store_true',help='Retry failed episodes in the existing run')
            q.add_argument('--max-output-tokens',type=int,default=128000)
            q.add_argument('--candidate-bundle')
    a=p.parse_args()
    if a.command=='manifest':
        value=dataset_manifest(a.dataset,a.split,a.category,a.task_id)
        output=a.output.resolve()
        if output.is_relative_to(a.dataset.resolve()):raise ValueError('Store the controller manifest outside the dataset')
        write_new(output,value);print(json.dumps(dict(tasks=len(value['tasks']),output=str(output))));return
    if a.command=='doctor':
        os.environ['RSI_RUNTIME_CONFIG']=str(a.runtime.resolve())
        from three_d_rsi.agent.runtime_config import runtime_config
        runtime_config();print(json.dumps(dict(status='configured',note='Namespace capability and bpy execution require the opt-in sandbox tests')));return
    state=a.state.resolve()
    if a.command=='init':
        registry=Registry(state/'registry');key=registry.initialize()
        from .store import SkillLibrary
        entries=SkillLibrary(state/'library').index_skills(registry.get(key))
        result={'bundle':key,'library_skills':entries}
    elif a.command=='inspect':
        bundle=Registry(state/'registry').get(a.bundle)
        from .runtime import settings
        from .access import visible_bundle
        access=settings(read(a.config) if a.config else {})['skill_access']
        view,receipt=visible_bundle(bundle,access)
        result=dict(access=receipt,context=retrieve(bundle,a.query,access=access) if a.query else view)
    else:
        manifest=validate_manifest(read(a.manifest))
        for task in manifest['tasks']:
            for path in [Path(task['gt']).resolve().parent,Path(task['public']).resolve()]:
                if state.is_relative_to(path) or path.is_relative_to(state):p.error('State must be outside task data')
        os.environ['RSI_RUNTIME_CONFIG']=str(a.runtime.resolve())
        if a.replay:
            if a.base_url or a.model or a.api_proxy:p.error('Choose replay or live API, not both')
            adapter=ReplayAdapter(read(a.replay))
        else:
            if not a.base_url or not a.model:p.error('--base-url and --model are required for live calls')
            if a.api_format=='responses':
                from .sdk_adapter import ResponsesAdapter
                adapter=ResponsesAdapter(a.base_url,a.model,max_tokens=a.max_output_tokens,proxy=a.api_proxy,reasoning_effort=a.reasoning_effort)
            else:adapter=ChatAdapter(a.base_url,a.model,max_tokens=a.max_output_tokens,proxy=a.api_proxy,reasoning_effort=a.reasoning_effort,thinking=a.thinking)
        result=Controller(state,adapter,read(a.config),skip_scoring=a.skip_scoring,task_concurrency=a.task_concurrency,resume_failed=a.resume_failed).run(manifest,a.run_id,a.candidate_bundle)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
