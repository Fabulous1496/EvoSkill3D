"""Official Codex / Claude Code tool loops behind a label-blind namespace boundary."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from .adapters import ACTOR,PLANNER,EVOLVER,CONSOLIDATOR,MANAGER,TRAIN_MANAGER,SELECTOR,parse_json_response
from .agent_relay import Relay
from .reliability import ResponseRetriesExhausted,ResponseFormatError,validate_response,corrected_payload
from .agent_contract import parse_object,normalize,REVISION
from .store import atomic,digest,read,write_new


class AgentAttemptsExhausted(ResponseRetriesExhausted):
    """RSI may skip this request without fabricating a model response."""


def binary_identity(path):
    path=Path(path).resolve()
    if not path.is_file() or not os.access(path,os.X_OK):raise ValueError('Missing executable official CLI binary')
    # Require a native binary, not a shell/npm shim dependent on an unmounted home.
    if path.read_bytes()[:4]!=b'\x7fELF':raise ValueError('Select the actual native Codex/Claude executable, not an npm shim')
    version=subprocess.check_output([str(path),'--version'],text=True,timeout=20).strip()
    return dict(version=version,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def cli_arguments(engine,model,effort,images):
    if engine=='codex':
        args=['/agent/cli','exec','--skip-git-repo-check','--ephemeral','--ignore-rules',
              '--dangerously-bypass-approvals-and-sandbox','--json','--color','never',
              '--output-last-message','/work/result.txt','--cd','/work']
        for image in images:args+=['--image',image]
        return args+['-']
    # All tool effects remain inside the external namespace. dontAsk prevents UI stalls.
    return ['/agent/cli','--bare','-p','--model',model,'--effort',effort,
            '--output-format','stream-json','--verbose','--no-session-persistence',
            '--permission-mode','dontAsk','--tools','Read,Write,Edit,Bash,Glob,Grep',
            '--allowedTools','Read,Write,Edit,Bash,Glob,Grep',
            '--strict-mcp-config','--mcp-config','{"mcpServers":{}}']


def parse_final(engine,work,log):
    if engine=='codex':
        result=Path(work)/'result.txt'
        info=result.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size>4*1024**2:
            raise ValueError('Agent final output must be a bounded regular file, never a link/device')
        completed=False
        for line in Path(log).read_text().splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('type') in {'turn.completed','turn.failed'}:completed=event['type']=='turn.completed'
        if not completed:raise ValueError('Codex has no completed terminal turn')
        text=result.read_text()
    else:
        results=[]
        for line in Path(log).read_text().splitlines():
            try:item=json.loads(line)
            except ValueError:continue
            if item.get('type')=='result':results.append(item)
        if len(results)!=1 or results[0].get('is_error') or results[0].get('subtype')!='success':
            raise ValueError('Official Claude session has no complete successful result')
        text=results[0].get('result','')
    text=text.strip()
    value=parse_object(text)
    if not isinstance(value,dict):raise ValueError('Official agent final response must be an object')
    return value


class OfficialAgentAdapter:
    def __init__(self, *, engine,binary,base_url,model,api_key,max_tokens=128000,
                 timeout=1800,reasoning_effort='high',proxy=None,rsi=False,max_requests=64,companion=None):
        if engine not in {'codex','claude'}:raise ValueError('Unknown official agent engine')
        if reasoning_effort not in {'low','medium','high','xhigh','max'}:raise ValueError('Unsupported effort')
        self.engine=engine;self.binary=str(Path(binary).resolve());self.companion=companion
        self.helpers={}
        if engine=='codex':
            host=Path(self.binary).parent/'codex-code-mode-host'
            if host.exists():self.helpers['codex-code-mode-host']=str(host)
            rg=Path(self.binary).parent.parent/'codex-path/rg'
            if rg.exists():self.helpers['rg']=str(rg)
        self.base_url=base_url;self.model=model;self.max_tokens=max_tokens;self.timeout=timeout
        self.reasoning_effort=reasoning_effort;self.proxy=proxy;self._api_key=api_key;self.rsi=rsi
        self.api_format='official-'+engine;self.max_requests=max_requests
        self.stop_requested=False
        self.management_decision_limit=16
        self.harness_identity=dict(engine=engine,**binary_identity(binary),
            helper_hashes={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in self.helpers.items()},
            companion_sha256=hashlib.sha256(Path(companion).read_bytes()).hexdigest() if companion else None,
            session_wall_seconds=timeout,max_requests_per_session=max_requests,
            max_session_attempts=6 if rsi else 1,tools='official native tools in isolated Linux namespaces',
            boundary_revision='official-agent-namespace-1',management_decision_limit=16)

    def call(self,role,payload,directory,public=None):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        if self.stop_requested and not (directory/'response.json').exists():
            from .campaign import PauseRequested
            raise PauseRequested('Scheduler requested a safe official-agent checkpoint')
        systems=dict(plan=PLANNER,actor=ACTOR,evolver=EVOLVER,consolidate=CONSOLIDATOR,manage=MANAGER,select=SELECTOR)
        if role=='manage' and payload.get('learning_protocol')=='train_then_test':systems['manage']=TRAIN_MANAGER
        if role=='actor':systems['actor']+='\nUse Blender 5.0.1 bpy. Return complete code; private scoring runs independently.'
        fingerprint=digest(dict(role=role,payload=payload,model=self.model,harness=self.harness_identity,
                                public={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(public).iterdir()) if p.is_file()} if public else None))
        owner=directory/'agent_identity.json'
        identity=dict(request_hash=fingerprint,harness=self.harness_identity,role=role)
        if owner.exists():
            if read(owner)!=identity:raise ValueError('Official agent cached input or harness changed')
        else:write_new(owner,identity)
        if (directory/'response.json').exists():return read(directory/'response.json')
        budget_root=directory
        while budget_root.parent.name=='retries':budget_root=budget_root.parent.parent
        budget_path=budget_root/'agent_session_budget.json'
        rejections=[]
        for prior in sorted((directory/'agent_attempts').glob('*/format_rejection.json')):
            rejections.append(read(prior))
        for attempt in range(6 if self.rsi else 1):
            if self.stop_requested:
                from .campaign import PauseRequested
                raise PauseRequested('Scheduler requested checkpoint before the next agent session')
            folder=directory/'agent_attempts'/f'{attempt:02d}'
            if (folder/'error.json').exists():continue
            if (folder/'started.json').exists() and not (folder/'final.json').exists():
                # Unknown interrupted sessions are durable failures, not silent rebilling.
                write_new(folder/'error.json',dict(type='InterruptedAgentSession',unix=time.time(),usage_unknown=True))
                continue
            if (folder/'final.json').exists():
                answer=read(folder/'final.json')
            else:
                used=read(budget_path)['used'] if budget_path.exists() else 0
                if used >= (6 if self.rsi else 1):break
                atomic(budget_path,dict(used=used+1,maximum=6 if self.rsi else 1))
                folder.mkdir(parents=True,exist_ok=True)
                write_new(folder/'started.json',dict(request_hash=fingerprint,attempt=attempt,unix=time.time()))
                answer=None
                try:
                    supplied=corrected_payload(payload,rejections)
                    answer=self._session(systems[role],supplied,folder,public)
                    write_new(folder/'raw_final.json',answer)
                    answer,changes=normalize(role,payload,answer)
                    write_new(folder/'normalization.json',dict(revision=REVISION,changes=changes))
                    validate_response(role,payload,answer)
                    preserve=supplied.get('harness_format_feedback',{}).get('preserve_code')
                    if role=='actor' and preserve is not None and answer['code']!=preserve:
                        raise ResponseFormatError('Format correction must preserve already valid code exactly')
                    write_new(folder/'final.json',answer)
                except Exception as exc:
                    if isinstance(exc,ResponseFormatError):
                        rejection=dict(kind='format',error=str(exc)[:1000],answer=answer if 'answer' in locals() else None)
                        write_new(folder/'format_rejection.json',rejection);rejections.append(rejection)
                    write_new(folder/'error.json',dict(type=type(exc).__name__,unix=time.time(),attempt=attempt,
                        note='Any error counts against the same six-session RSI limit; raw CLI and wire evidence retained'))
                    if not self.rsi:break
                    continue
            write_new(directory/'response.json',answer)
            self._cost(directory)
            return answer
        self._cost(directory)
        raise AgentAttemptsExhausted('Official agent session attempts exhausted; retained for later recovery')

    def _cost(self,directory):
        receipts=[read(p) for p in sorted(directory.glob('agent_attempts/*/wire/*/receipt.json'))]
        started=list(directory.glob('agent_attempts/*/wire/*/started.json'))
        known=[r['usage']['total_tokens'] for r in receipts if type((r.get('usage') or {}).get('total_tokens')) is int]
        record=dict(seconds=sum(r.get('seconds',0) for r in receipts),
            usage=dict(total_tokens=sum(known)) if len(known)==len(started) and started else None,
            wire_requests=len(started),known_wire_tokens=sum(known),unknown_wire_usage=len(started)-len(known),
            harness=self.harness_identity)
        if not (directory/'cost.json').exists():write_new(directory/'cost.json',record)

    def _session(self,system,payload,folder,public):
        input_dir=folder/'input';work=folder/'work';input_dir.mkdir();work.mkdir()
        (input_dir/'payload.json').write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True))
        images=[]
        if public:
            # Copy only already-filtered public snapshots. No family/class/GT metadata.
            for path in Path(public).iterdir():
                if path.is_file():shutil.copyfile(path,input_dir/path.name)
            cameras=read(input_dir/'cameras.json')
            images=['/input/'+r['image'] for r in cameras['cameras']]
        if self.engine=='codex':
            config='\n'.join([f'model = {json.dumps(self.model)}','model_provider = "benchmark"',
                f'model_reasoning_effort = {json.dumps(self.reasoning_effort)}','approval_policy = "never"',
                'sandbox_mode = "danger-full-access"','web_search = "disabled"',
                '[model_providers.benchmark]','name = "Frozen benchmark gateway"',
                'base_url = "http://127.0.0.1:18080/v1"','env_key = "OPENAI_API_KEY"','wire_api = "responses"',
                'request_max_retries = 0','stream_max_retries = 0','supports_websockets = false',''])
            (input_dir/'config.toml').write_text(config)
        prompt=(system+'\nYou are running inside the official '+self.engine+' agent harness. Preserve its native tool loop. '
                'Read /input/payload.json for the complete role input. Read /input/cameras.json and all image files listed there when present. '
                'You may use native shell/file/image tools inside this isolated workspace. No Blender runtime, GT, scorer or external internet is available here. '
                'Blender code is executed independently after your final response. Return the role JSON as your final message; do not output a file path instead. '
                'Tool calls and shell checks are internal agent work, not additional scored reconstruction attempts.\n')
        argv=cli_arguments(self.engine,self.model,self.reasoning_effort,images)
        from .agent_namespace import __file__ as namespace_script
        from three_d_rsi.agent.runtime_config import bootstrap_env
        # A short temporary socket path avoids AF_UNIX's 108-byte filename limit.
        with tempfile.TemporaryDirectory(prefix='rsi-agent-') as tmp:
            tmp=Path(tmp);root=tmp/'root';root.mkdir()
            socket=tmp/'relay.sock'
            spec=dict(engine=self.engine,binary=self.binary,companion=self.companion,helpers=self.helpers,input=str(input_dir.resolve()),
                      work=str(work.resolve()),relay=str(socket),argv=argv,memory_gib=8,max_tokens=self.max_tokens,
                      receipt_path=str((folder/'namespace_resources.json').resolve()))
            spec_path=tmp/'session.json';spec_path.write_text(json.dumps(spec))
            # This manifest contains no secret, no host GT and no full parent environment.
            write_new(folder/'invocation.json',dict(argv=argv,harness=self.harness_identity,model=self.model))
            command=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--kill-child=SIGKILL',
                     '--net','--ipc','--uts',sys.executable,namespace_script,str(root),str(spec_path)]
            failure_root=folder.parent.parent
            while failure_root.parent.name=='retries':failure_root=failure_root.parent.parent
            with Relay(socket,folder/'wire',base_url=self.base_url,api_key=self._api_key,model=self.model,
                       engine=self.engine,proxy=self.proxy,max_tokens=self.max_tokens,max_requests=self.max_requests,
                       failure_budget=failure_root/'upstream_failure_budget.json',failure_limit=6 if self.rsi else 1) as relay:
                with (folder/'events.jsonl').open('wb') as stdout,(folder/'stderr.log').open('wb') as stderr:
                    child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                                           env=bootstrap_env(),start_new_session=True,close_fds=True)
                    try:child.communicate(prompt.encode(),timeout=self.timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait();raise TimeoutError('Official agent session wall limit')
                receipts=relay.receipts()
            if child.returncode:raise RuntimeError('Official agent CLI failed; inspect retained stderr')
            generations=[r for r in receipts if r.get('returned_models')]
            if not generations or any(not r.get('identity_verified') for r in generations):
                raise ValueError('Official agent returned model identity is unverified')
            # An unfinished generation must not be accepted just because a file was written.
            if not all(r.get('terminal') for r in generations):raise ValueError('Official agent incomplete upstream response')
            return parse_final(self.engine,work,folder/'events.jsonl')
