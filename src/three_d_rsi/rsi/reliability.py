"""Bounded protocol/transport recovery, with immutable attempts and counted calls."""
import ast
import copy
import hashlib
import json
import time
from pathlib import Path
from .store import digest, read, write_new

FORMAT_ATTEMPTS = 3
TRANSPORT_ATTEMPTS = 8
TRANSPORT_DELAYS = (30, 60, 120, 240, 300, 300, 300)

class ResponseFormatError(ValueError):
    pass

class RetryableTransportError(RuntimeError):
    pass

class ResponseRetriesExhausted(RuntimeError):
    pass

def require(condition, message):
    if not condition:raise ResponseFormatError(message)

def strings(value, maximum, width, minimum=0):
    return isinstance(value,list) and minimum<=len(value)<=maximum and all(isinstance(x,str) and len(x)<=width for x in value)

def validate_response(role, payload, answer):
    require(isinstance(answer,dict),'Return one JSON object, not an array or string')
    if role=='actor':
        require(set(answer)=={'code','used_skills','summary'},'Actor requires exactly code, used_skills, summary; no missing or extra fields')
        require(isinstance(answer['code'],str) and 0<len(answer['code'])<=200000,'code must be a nonempty Python source string of at most 200000 characters')
        require(strings(answer['used_skills'],64,100),'used_skills must be an array of at most 64 skill/tool IDs; use [] if none')
        context=payload.get('skill_context',{})
        available={**context.get('skills',{}),**context.get('tools',{})}
        require(all(k in available for k in answer['used_skills']),'used_skills may contain only IDs in the supplied skill_context')
        require(isinstance(answer['summary'],str) and len(answer['summary'])<=16000,'summary must be a string of at most 16000 characters')
        # Do not repair Python programs; this detects only a common serialization mistake.
        code=answer['code']
        if '\\n' in code and '\n' not in code:
            try:ast.parse(code)
            except SyntaxError:raise ResponseFormatError('code has double-escaped line breaks; JSON decoding must yield actual Python newlines, not literal backslash-n separators')
    elif role=='plan':
        require(strings(answer.get('queries'),8,500,1),'queries must contain 1 to 8 strings of at most 500 characters')
    elif role=='evolver':
        if set(answer)=={'inspect_views'}:
            require('inspection' not in payload,'Only one preview request batch is permitted')
            require(payload.get('execution',{}).get('status')=='complete','No generated model is available for preview; return feedback and lesson')
            from .previews import validate_request
            try:validate_request(answer['inspect_views'],payload['scores'])
            except (ValueError,KeyError,TypeError) as exc:raise ResponseFormatError('Invalid inspect_views: '+str(exc)[:300]) from None
            return
        required={'feedback','lesson'};allowed=required|({'continue','queries'} if payload.get('autonomous') else set())
        require(required<=set(answer) and not set(answer)-allowed,'Return feedback and lesson, plus continue/optional queries only when autonomous=true')
        require(all(isinstance(answer[k],str) and len(answer[k])<=16000 for k in required),'feedback and lesson must be strings of at most 16000 characters')
        if payload.get('autonomous'):
            require(type(answer.get('continue')) is bool,'continue must be a JSON boolean')
            require(strings(answer.get('queries',[]),8,500),'queries must be an array of at most 8 short strings')
    elif role=='manage':
        require(isinstance(answer.get('reason'),str) and bool(answer['reason'].strip()),'Every management action requires a nonempty reason')
        action=answer.get('action');require(action in {'wait','recall','analyze','validate','update','rollback','inspect_bundle'},'Unknown management action')
        if payload.get('learning_protocol') == 'train_then_test':
            require(action != 'validate', 'Use update to adopt Train experience, or wait; this protocol has no development gate')
        if action=='inspect_bundle':
            require(type(answer.get('offset',0)) is int and answer.get('offset',0)>=0,'Inspection offset must be a nonnegative integer')
            require(answer.get('section','skills') in {'skills','tools','edges'},'Unknown inspection section')
            require(isinstance(answer.get('query',''),str) and len(answer.get('query',''))<=2000,'Invalid inspection query')
            require(answer.get('node_id') is None or (isinstance(answer['node_id'],str) and 0<len(answer['node_id'])<=100),'Invalid inspection node ID')
        if action=='recall':require(isinstance(answer.get('query'),str) and len(answer['query'])<=2000,'query must be a short string')
        if action=='analyze':require(isinstance(answer.get('analysis_code'),str) and len(answer['analysis_code'])<=50000,'analysis_code must be a Python string of at most 50000 characters')
        if action in {'validate','update'}:require(isinstance(answer.get('proposal'),dict),'update/validate requires a proposal object')
        if action=='rollback':require(answer.get('bundle') in payload.get('available_rollback_versions',[]),'rollback must name an available ancestor')
    elif role=='select':
        require(answer.get('decision') in {'accept','keep','revise'} and isinstance(answer.get('reason'),str) and bool(answer['reason'].strip()),'Selection requires decision=accept/keep/revise and a nonempty reason')
    elif role=='consolidate':
        require(set(answer) in ({'analysis_code'},{'proposal'}),'Consolidation requires proposal or analysis_code')

def response_sha(directory):
    p=Path(directory)/'response.json'
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None

def corrected_payload(payload, rejections):
    result=copy.deepcopy(payload)
    bad=[r for r in rejections if r['kind']=='format']
    if bad:
        last=bad[-1]
        result['harness_format_feedback']=dict(error=last['error'],previous_response=last.get('answer'),
            instruction='Correct serialization/schema only. No new quality feedback was supplied. Return all required fields. Preserve any already valid Python code exactly; do not improve or redesign the scene.')
        for r in bad:
            code=(r.get('answer') or {}).get('code') if isinstance(r.get('answer'),dict) else None
            if isinstance(code,str) and len(code)<=200000:
                try:ast.parse(code)
                except SyntaxError:continue
                result['harness_format_feedback']['preserve_code']=code
                break
    return result

def validated_call(call, role, payload, directory, public=None, *, validate=None):
    """Retry protocol failures before execution, never regenerate after score feedback."""
    directory=Path(directory);rejections=[]
    attempt=0
    while True:
        formats=sum(r['kind']=='format' for r in rejections)
        transports=sum(r['kind']=='transport' for r in rejections)
        if formats>=FORMAT_ATTEMPTS:
            raise ResponseRetriesExhausted(f'{role} response format rejected after {FORMAT_ATTEMPTS} attempts; checkpoints retained')
        if transports>=TRANSPORT_ATTEMPTS:
            raise RetryableTransportError('Bounded transport retries exhausted; checkpoints retained')
        current=directory if attempt==0 else directory/'retries'/f'{attempt:02d}'
        supplied=corrected_payload(payload,rejections)
        journal=current/'rejection.json'
        if journal.exists():
            rejected=read(journal)
            if rejected['payload_hash']!=digest(dict(role=role,payload=supplied)) or rejected['response_sha256']!=response_sha(current):
                raise ValueError('Rejected attempt evidence or input changed')
            rejections.append(rejected);attempt+=1;continue
        # Persisted rejection time prevents restarts from bypassing or restarting cooldown.
        # Legacy journals also carry unix, so existing three-attempt checkpoints can continue.
        if rejections and rejections[-1]['kind']=='transport':
            last=rejections[-1]
            deadline=last.get('retry_not_before_unix',last['unix']+TRANSPORT_DELAYS[transports-1])
            remaining=max(0,deadline-time.time())
            while remaining>0:
                delay=min(30,remaining);time.sleep(delay);remaining-=delay
        answer=None
        try:
            answer=call(role,supplied,current,public)
            validate_response(role,payload,answer)
            preserved=supplied.get('harness_format_feedback',{}).get('preserve_code')
            if role=='actor' and preserved is not None:
                require(answer['code']==preserved,'Format correction must preserve the already valid code exactly')
            if validate is not None:validate(answer)
            return answer
        except (ResponseFormatError,RetryableTransportError) as exc:
            rejected=dict(kind='transport' if isinstance(exc,RetryableTransportError) else 'format',
                error=str(exc)[:1000],answer=answer,payload_hash=digest(dict(role=role,payload=supplied)),
                response_sha256=response_sha(current),attempt=attempt,unix=time.time())
            if rejected['kind']=='transport' and transports+1<TRANSPORT_ATTEMPTS:
                rejected['retry_not_before_unix']=rejected['unix']+TRANSPORT_DELAYS[transports]
            write_new(journal,rejected);rejections.append(rejected);attempt+=1
