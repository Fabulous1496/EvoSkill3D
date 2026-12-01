"""Official dsh, fresh bounded Evolver sessions and unchanged code-only Actor."""
import boot
import contextvars
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from config import NODE, patches
import adapter as original
from adapter import DeepSeekAdapter
from relay import Relay
import guided_actor
from guided_native import parse_final
from three_d_rsi.rsi.store import read, write_new, encoded
from three_d_rsi.rsi.reliability import ResponseFormatError, require, validate_response as base_validate
from three_d_rsi.agent.runtime_config import bootstrap_env
from memory import context, export

ROLE = contextvars.ContextVar('batch_role')
VIEW = contextvars.ContextVar('batch_view')


def joined(parent):
    class Joined(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.active=0; self.condition=threading.Condition()
            previous=self.server.RequestHandlerClass.do_POST
            owner=self
            def tracked(handler):
                with owner.condition: owner.active+=1
                try: return previous(handler)
                finally:
                    with owner.condition:
                        owner.active-=1; owner.condition.notify_all()
            self.server.RequestHandlerClass.do_POST=tracked
        def receipts(self):
            deadline=time.monotonic()+self.timeout+30
            with self.condition:
                while self.active:
                    remaining=deadline-time.monotonic()
                    if remaining<=0: raise TimeoutError('Native request receipt join timed out; evidence retained')
                    self.condition.wait(timeout=min(1,remaining))
            return super().receipts()
    return Joined


def accept_receipts(receipts):
    if not receipts: raise ValueError('No generation receipts')
    # A failed, recovered HTTP request is evidence, not grounds to reject a later
    # valid final. Any returned foreign model is always disqualifying.
    if any(r.get('returned_models') and r['returned_models'] != [boot.MODEL] for r in receipts):
        raise ValueError('A request returned a foreign model')
    last=receipts[-1]
    if not (last.get('http_status')==200 and last.get('terminal') and last.get('identity_verified')
            and last.get('stop_reasons')==['end_turn']):
        raise ValueError('Final generation is not a complete verified end_turn')
    return dict(recovered_requests=sum(not(r.get('terminal') and r.get('identity_verified')) for r in receipts[:-1]),
        verified_final=True, historical_errors_preserved=True)


class BoundedRelay(joined(Relay)):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous=self.server.RequestHandlerClass.do_POST
        owner=self
        def bounded(handler):
            if handler.path.split('?')[0]=='/v1/messages':
                length=int(handler.headers.get('Content-Length','0'))
                if length>boot.POLICY['native_request_bytes']:
                    write_new(owner.records/('context-rejected-'+str(__import__('time').time_ns())+'.json'),
                        dict(bytes=length, maximum=boot.POLICY['native_request_bytes']))
                    handler.send_error(413, 'Compact context and finish with a concise JSON decision'); return
            return previous(handler)
        self.server.RequestHandlerClass.do_POST=bounded


def evolver_patches():
    result=patches()
    provider=next(p['config'] for p in result if p['id']=='llm-deepseek')
    provider['maxTokens']=boot.POLICY['evolver_max_tokens']
    provider['models'][0].update(contextWindow=boot.POLICY['evolver_context_window'],
        maxTokens=boot.POLICY['evolver_max_tokens'])
    result.append(dict(id='compaction-basic', config=dict(auto=True,
        thresholdRatio=.55, headroomTokens=32768, retainTokens=12000,
        maxTokens=8192, compactionRetries=1, maxOverflowRetries=1)))
    return result


SELECT = '''You are the Evolver retrieving reusable skills for a code-only Blender Actor.
Read /input/payload.json and inspect /input/evidence/ references when useful. Derive
functional subgoals from the public images and calibrated cameras, not asset labels.
Browse the Library catalog, descend Tree parent/child branches and inspect graph.json.
Find relevant seed nodes, follow evidence-weighted associations for complementary
skills (normally at most two hops), then check conditions and counterexamples in
nodes/<id>.json. Associations do not prove causality or executable prerequisites.
Select only useful complete skills. The host includes all ancestors, code dependencies
and foundation tools and orders dependencies first. Avoid loading the whole library.
Return JSON {"action":"wait","reason":"why these skills fit",
"seeds":["id"],"queries":["id"],"graph_paths":[["id","id"]],
"guidance":"short task-specific instructions"}. Use [] if no learned skill applies.
graph_paths must follow actual association edges. Queries can also come from Tree
discovery; paths are optional when Graph contributes nothing. Test is read-only:
no evaluation feedback, no writing skills, no learning. Finish promptly; do not solve
the reconstruction yourself or create exploratory scripts unless necessary.'''

REVIEW = '''You are the Evolver maintaining a compact reusable Blender skill Library.
This is one five-task maintenance closure: initial five results, up to two targeted
retry waves, and final synthesis. Read /input/payload.json; inspect selected reference
or predicted contact sheets, actual Actor code and compact numeric feedback in
/input/evidence/ only when useful. Raw trajectories are evidence on disk, not memory
to repeat. Distinguish API/infrastructure faults, code failures and modeling failures.
Extract parameterized reusable methods, conditions, counterexamples, executable
helpers and real training evidence refs. Merge duplicates, refine broad nodes,
remove harmful redundancy, organize same-domain Tree parents, and propose useful
Graph associations grounded in training or explicitly labeled content_prior.
Tree hierarchy, undirected associations and directed code dependencies are distinct.
Do not treat co-retrieval as proven use or improvement; report evidence and uncertainty.
Keep active bundle within library_utf8_bytes; use incremental patches, preserving
important technical detail, complete code, dependencies and provenance. Existing
evidence refs remain valid. Avoid wholesale vague summaries or task-specific answers
masquerading as general skills. Empty proposals are allowed when evidence is weak.
Return JSON {"action":"wait" or "update","reason":"evidence-based decision",
"summary":"compressed durable lessons, at most 2400 characters",
"retry":[{"task":"item-01","feedback":"specific corrective instruction"}],
"proposal":{...}}. Omit proposal for wait. Choose zero, one or two tasks worth
retrying; after the first review choose only among retry_targets, with attempts<3.
The final review must return retry:[]. Each task has at most 3 scored attempts.
Do not retry every task automatically. Use score changes to separate supported
lessons from hypotheses. No further analysis tool or continuation is required after
returning this JSON. The host runs Actor and evaluator independently.
Skill schema EXACTLY: skill_id,home_library(S1..S5),parent_id,kind='skill',title,
method,conditions,counterexamples,code,dependencies,evidence_refs. Tools map ID to
{code,dependencies}. Patch allowed keys: upsert_skills,remove_skills,tools,
remove_tools,edges. When supplied, edges REPLACE all associations and contain only
endpoints:[ID,ID],weight:0..1,provenance_refs:[training-ref or content_prior].
Rebind or remove edges whenever incident node content changes. Never invent evidence.
Every new or updated skill needs evidence_refs from allowed_evidence_refs.'''


def validate(role, payload, answer):
    if payload.get('stage') not in {'retrieve','review'}:
        return base_validate(role,payload,answer)
    require(isinstance(answer,dict) and answer.get('action') in {'wait','update'},'Return a decision JSON object')
    require(isinstance(answer.get('reason'),str) and bool(answer['reason'].strip()),'Give a reason')
    bundle, callback=VIEW.get()
    try:
        if payload['stage']=='retrieve':
            require(answer['action']=='wait','Retrieval must be read-only')
            require(isinstance(answer.get('guidance'),str) and len(answer['guidance'])<=8000,'Short guidance required')
            for key in ('seeds','queries'):
                require(isinstance(answer.get(key),list) and all(isinstance(k,str) for k in answer[key]),'Select ID lists')
                context(bundle,answer[key])
            pairs={frozenset(e['endpoints']) for e in bundle['edges']}
            require(isinstance(answer.get('graph_paths',[]),list),'graph_paths must be a list')
            for path in answer.get('graph_paths',[]):
                require(isinstance(path,list) and len(path)>=2 and all(isinstance(k,str) for k in path),'Invalid graph path')
                require(all(frozenset([a,b]) in pairs for a,b in zip(path,path[1:])),'Graph path must use real association edges')
        else:
            require(isinstance(answer.get('summary'),str) and len(answer['summary'])<=2400,'Compress summary to <=2400 characters')
            retries=answer.get('retry')
            require(isinstance(retries,list) and len(retries)<=boot.POLICY['retry_tasks_per_batch'],
                    'Too many retry tasks for this configured batch')
            names=[]
            for row in retries:
                key=row['task']; names.append(key)
                require(key in payload['attempts'] and payload['attempts'][key]<3,'Unknown or exhausted task')
                require(key not in payload.get('non_retryable_tasks',[]),'Scoring infrastructure faults need scoring-only recovery; do not regenerate')
                require(isinstance(row.get('feedback'),str) and 0<len(row['feedback'])<=8000,'Provide actionable retry feedback')
            require(len(names)==len(set(names)),'No duplicate retry tasks')
            if payload['retry_targets'] is not None:
                require(set(names)<=set(payload['retry_targets']),'Do not expand retry target set after first review')
            if payload['final']: require(not retries,'Final review cannot start another retry')
            if answer['action']=='update': callback(answer['proposal'])
    except (KeyError,TypeError,ValueError,SyntaxError) as exc:
        raise ResponseFormatError('Batch contract: '+str(exc)[:800]) from None


class BatchAdapter(DeepSeekAdapter):
    def __init__(self, base_url, api_key, tools_info):
        super().__init__(base_url,api_key)
        self.harness_identity.update(batch_protocol=boot.POLICY, role_sessions='fresh independent sessions')
        import three_d_rsi.rsi.official_agent as official
        official.validate_response=validate
        import environment
        self._session=self.session
        self.tool_epoch=environment.enable(self,tools_info)
        guided_actor.ActorRelay=joined(guided_actor.ActorRelay)

    def batch_call(self, payload, directory, bundle, source, callback=None):
        folder=Path(directory);folder.mkdir(parents=True,exist_ok=True)
        payload_path=folder/'payload.json'
        if payload_path.exists(): payload=read(payload_path)
        else: write_new(payload_path,payload)
        token=VIEW.set((bundle,callback));r=ROLE.set((bundle,Path(source)))
        try: return self.call('manage',payload,folder)
        finally: VIEW.reset(token);ROLE.reset(r)

    def session(self, system, payload, folder, public):
        if payload.get('stage') not in {'retrieve','review'}:
            return guided_actor.actor_session(payload,Path(folder),public,self)
        bundle,evidence=ROLE.get()
        source,work=folder/'input',folder/'work';source.mkdir();work.mkdir()
        (source/'payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
        (source/'patch.yml').write_text(json.dumps(evolver_patches()))
        export(bundle,source/'library')
        shutil.copytree(evidence,source/'evidence')
        prompt=(SELECT if payload['stage']=='retrieve' else REVIEW)+(
            '\nYou are in the official dsh native tool loop. Python image/geometry tools and '
            '/reference/agent-tools/README.md and /reference/blender-python are preinstalled. '
            'Read small relevant files. Do not install packages. Never read every full image or '
            'all historical code. Use at most 24 model requests; finish within 1200 seconds. '
            'Return final JSON in your last message, not merely in a workspace file.')
        argv=['/agent/cli','/agent/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js','headless',
            '--patch','/input/patch.yml','--json','--permission-mode','danger-full-access','--approval-policy','never','-']
        with tempfile.TemporaryDirectory(prefix='batch-dsh-') as tmp:
            tmp=Path(tmp);(tmp/'root').mkdir();sock=tmp/'relay.sock'
            spec=dict(engine='deepseek',binary=str(NODE),package=str(boot.RUNTIME['harness_package']),
                helpers={'node':str(NODE),'python3':str(Path(sys.executable).resolve())},companion=None,
                input=str(source.resolve()),work=str(work.resolve()),relay=str(sock),argv=argv,memory_gib=8,
                max_tokens=32768,receipt_path=str((folder/'namespace_resources.json').resolve()))
            path=tmp/'spec.json';path.write_text(json.dumps(spec))
            write_new(folder/'invocation.json',dict(argv=argv,policy=boot.POLICY,model=boot.MODEL))
            failure_root=folder.parent.parent
            with BoundedRelay(sock,folder/'wire',base_url=self.base_url,api_key=self._api_key,
                model=boot.MODEL,proxy=None,max_tokens=32768,max_requests=24,timeout=900,
                failure_budget=failure_root/'upstream_failure_budget.json',failure_limit=6) as relay:
                command=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork',
                    '--kill-child=SIGKILL','--net','--ipc','--uts',sys.executable,
                    str(boot.BASE/'namespace.py'),str(tmp/'root'),str(path)]
                with (folder/'events.jsonl').open('wb') as stdout,(folder/'stderr.log').open('wb') as stderr:
                    child=original.subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                        env=bootstrap_env(),start_new_session=True,close_fds=True)
                    try: child.communicate(prompt.encode(),timeout=1200)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait();raise TimeoutError('Bounded Evolver session')
                write_new(folder/'process.json',dict(returncode=child.returncode))
                receipts=relay.receipts()
            if child.returncode: raise RuntimeError('Native dsh did not complete; evidence retained')
            acceptance=accept_receipts(receipts)
            answer=parse_final(folder/'events.jsonl')
            write_new(folder/'acceptance.json',acceptance)
            return answer
