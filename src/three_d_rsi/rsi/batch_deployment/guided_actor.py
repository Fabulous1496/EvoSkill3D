import boot
"""Official dsh code-only Actor, with direct public images instead of exploration."""
import base64
import hashlib
import contextvars
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from relay import Relay as BaseRelay
from config import TOOLS as BASE, MODEL, NODE, MAX_TOKENS, SESSION_SECONDS, patches
from three_d_rsi.rsi.store import read, write_new
from three_d_rsi.rsi.agent_contract import parse_object
from three_d_rsi.agent.runtime_config import bootstrap_env

ROLE=contextvars.ContextVar('codeonly_role')

def parse_code(path):
    finals=[]
    for line in Path(path).read_text().splitlines():
        try:event=json.loads(line)
        except ValueError:continue
        if event.get('type')=='final':finals.append(event)
    if len(finals)!=1 or (finals[0].get('reason') or {}).get('kind')!='completed':
        from rsi_verified_final import accept_saved_final
        recovered = accept_saved_final(Path(path).parent)
        if recovered is not None:return recovered
        raise ValueError('Official dsh has no completed terminal Actor output')
    from response_code import extract_code,SubmissionFormatError
    from three_d_rsi.rsi.reliability import ResponseFormatError
    try:code=extract_code(finals[0].get('text',''))
    except SubmissionFormatError as exc:
        raise ResponseFormatError(str(exc)) from None
    raw=finals[0].get('text','').encode()
    audit=dict(parser_revision='framework-adaptive-v9',raw_sha256=hashlib.sha256(raw).hexdigest(),
        code_sha256=hashlib.sha256(code.encode()).hexdigest(),raw_bytes=len(raw),code_bytes=len(code.encode()),
        normalized=code!=raw.decode(),source_evidence=str(Path(path).name),code_logic_rewritten=False)
    receipt=Path(path).parent/('submission-parse-'+audit['raw_sha256']+'.json')
    if not receipt.exists():write_new(receipt,audit)
    return dict(code=code,used_skills=[],summary='')

def actor_input(payload, public):
    public=Path(public)
    cameras=read(public/'cameras.json')
    model=dict(instruction=payload['instruction'],cameras=cameras,
        skill_context=payload.get('skill_context',{}),harness_limits=payload.get('harness_limits',{}),
        round=payload.get('round',1),previous=payload.get('previous'))
    if payload.get('harness_format_feedback'):model['harness_format_feedback']=payload['harness_format_feedback']
    images=[]
    for camera in cameras['cameras']:
        image=(public/camera['image']).resolve()
        if image.parent!=public.resolve() or image.suffix.lower()!='.png':raise ValueError('Invalid public image')
        images.append(dict(type='image',source=dict(type='base64',media_type='image/png',
            data=base64.b64encode(image.read_bytes()).decode())))
    return model,images

def attach(body, images):
    body=json.loads(json.dumps(body))
    body.pop('tools',None)
    body['tool_choice']=dict(type='none')
    users=[m for m in body['messages'] if m.get('role')=='user']
    if not users:raise ValueError('Missing native user message')
    user=users[-1]
    if isinstance(user.get('content'),str):user['content']=[dict(type='text',text=user['content'])]
    user['content']+=images
    return body

class ActorRelay(BaseRelay):
    def __init__(self,*args,images,**kwargs):
        super().__init__(*args,**kwargs)
        handler=self.server.RequestHandlerClass
        original=handler.do_POST
        relay=self
        def direct(request):
            if request.path.split('?')[0]!='/v1/messages':return original(request)
            if relay.count:
                write_new(relay.records/'unexpected-tool-continuation.json',dict(
                    reason='Code-only Actor returned tool calls instead of final code; preserve first response'))
                request.send_error(422,'Code-only Actor requires a final code reply, not a tool continuation');return
            length=int(request.headers.get('Content-Length','0'))
            if not 0<length<=64*1024**2:request.send_error(413);return
            body=attach(json.loads(request.rfile.read(length)),images)
            raw=json.dumps(body).encode()
            previous,old_length=request.rfile,request.headers['Content-Length']
            request.rfile=io.BytesIO(raw)
            request.headers.replace_header('Content-Length',str(len(raw)))
            try:return original(request)
            finally:
                request.rfile=previous
                request.headers.replace_header('Content-Length',old_length)
        handler.do_POST=direct

def actor_session(payload,folder,public,adapter):
    import adapter as native
    source,work=folder/'input',folder/'work'
    source.mkdir();work.mkdir()
    (source/'payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    (source/'patch.yml').write_text(json.dumps(patches()))
    for path in Path(public).iterdir():
        if path.is_file():shutil.copyfile(path,source/path.name)
    model,images=actor_input(payload,public)
    prompt=('Reconstruct the object or scene from the supplied calibrated RGB images using Blender 5.0.1 Python. '
        'The images, camera calibration and available skill code are supplied directly below. '
        'Return ONLY the complete executable Python source, without an explanation, plan, report or JSON metadata. '
        'Do not call tools, install dependencies, run exploratory analyses, render or execute Blender here. '
        'The harness executes and scores your code after this reply. Follow the supplied execution and scene constraints. '
        'Use reusable skill code when applicable, with /input/skills on sys.path.\n\n'+json.dumps(model,ensure_ascii=False))
    argv=['/agent/cli','/agent/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js','headless',
        '--patch','/input/patch.yml','--json','--permission-mode','danger-full-access','--approval-policy','never','-']
    with tempfile.TemporaryDirectory(prefix='rsi-code-') as tmp:
        tmp=Path(tmp);(tmp/'root').mkdir();sock=tmp/'relay.sock'
        spec=dict(engine='deepseek',binary=str(NODE),package=str(boot.RUNTIME['harness_package']),
            helpers={'node':str(NODE),'python3':str(Path(sys.executable).resolve())},companion=None,
            input=str(source.resolve()),work=str(work.resolve()),relay=str(sock),argv=argv,memory_gib=8,
            max_tokens=MAX_TOKENS,receipt_path=str((folder/'namespace_resources.json').resolve()))
        path=tmp/'spec.json';path.write_text(json.dumps(spec))
        write_new(folder/'invocation.json',dict(argv=argv,model=MODEL,harness=adapter.harness_identity,
            actor_mode='code_only_inline_public_inputs',max_tokens=MAX_TOKENS))
        failure_root=folder.parent.parent
        while failure_root.parent.name=='retries':failure_root=failure_root.parent.parent
        with ActorRelay(sock,folder/'wire',images=images,base_url=adapter.base_url,api_key=adapter._api_key,
            model=MODEL,proxy=None,max_tokens=MAX_TOKENS,max_requests=64,timeout=900,
            failure_budget=failure_root/'upstream_failure_budget.json',failure_limit=6) as relay:
            command=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--kill-child=SIGKILL',
                '--net','--ipc','--uts',sys.executable,str(BASE/'namespace.py'),str(tmp/'root'),str(path)]
            write_new(folder/'namespace_spec.json',spec)
            with (folder/'events.jsonl').open('wb') as stdout,(folder/'stderr.log').open('wb') as stderr:
                child=native.subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,
                    env=bootstrap_env(),start_new_session=True,close_fds=True)
                try:child.communicate(prompt.encode(),timeout=SESSION_SECONDS)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
                    raise TimeoutError('Official dsh Actor session wall limit')
            write_new(folder/'process.json',dict(returncode=child.returncode))
            receipts=relay.receipts()
        from rsi_verified_final import accept_saved_final
        recovered = accept_saved_final(folder)
        if recovered is not None:return recovered
        if child.returncode:raise RuntimeError('Official dsh Actor failed; raw events retained')
        if not receipts or any(not r.get('terminal') or not r.get('identity_verified') for r in receipts):
            raise ValueError('Incomplete generation or wrong model')
        return parse_code(folder/'events.jsonl')
