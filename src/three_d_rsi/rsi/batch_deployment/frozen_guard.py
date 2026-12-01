"""Apply the baseline five-normal/separate-error budget to each RSI Actor attempt."""
import contextlib
import contextvars
import fcntl
import importlib.util
import inspect
import io
import json
from pathlib import Path
import threading
import time
import textwrap

import frozen_budget as budget
retrieval_budget=budget  # Unused: this entry never calls Evolver.
ROLE_KIND=contextvars.ContextVar('bounded_rsi_role',default=None)

def root(directory):
    directory=Path(directory)
    while directory.parent.name=='retries':directory=directory.parent.parent
    return directory

def guard_relay(parent,limit,ledger,*,actor=False):
    import guided_actor
    class BoundedRelay(parent):
        def receipts(self):
            if not actor:return super().receipts()
            deadline=time.monotonic()+self.timeout+30
            with self.condition:
                while self.active:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError('Actor receipt join exceeded its bounded wait')
                    self.condition.wait(timeout=min(1,remaining))
            return guided_actor.BaseRelay.receipts(self)
        def __init__(self,*args,images=None,**kwargs):
            guarded=actor or ROLE_KIND.get()=='retrieve'
            if guarded:kwargs['max_requests']=limit+4+5
            super().__init__(*args,**kwargs)
            if not guarded:return
            owner=self;directory=root(self.records.parents[2])
            original=self.server.RequestHandlerClass.do_POST;admission=threading.Lock()
            def bounded(handler):
                endpoint=handler.path.split('?')[0]
                if endpoint not in {'/v1/messages','/v1/messages/count_tokens'}:return original(handler)
                length=int(handler.headers.get('Content-Length','0'))
                if not 0<length<=64*1024**2:return original(handler)
                raw=handler.rfile.read(length)
                try:body=json.loads(raw)
                except ValueError:handler.rfile=io.BytesIO(raw);return original(handler)
                if body.get('model')!=owner.model:handler.rfile=io.BytesIO(raw);return original(handler)
                key=str((owner.records/f'{owner.count:04d}').relative_to(directory))
                metadata=endpoint.endswith('/count_tokens')
                allowed,used,reason=ledger.reserve(directory,key,metadata)
                if not allowed:
                    ledger.mark_limit(directory,reason)
                    data=json.dumps(dict(type='error',error=dict(type='invalid_request_error',
                        message='Local role request budget exhausted; no upstream request made.'))).encode()
                    handler.send_response(400);handler.send_header('Content-Type','application/json')
                    handler.send_header('Content-Length',str(len(data)));handler.end_headers();handler.wfile.write(data);return
                if not metadata and actor:
                    body=guided_actor.attach(body,images)
                    body=ledger.body_with_notice(body,used,'claude')
                elif not metadata:
                    notice=('Retrieval has at most 20 normal model requests across all sessions, overriding the historical 24. '
                        'API/format errors use a separate maximum of 3 retries. Use the supplied catalog and overview; '
                        'inspect only relevant nodes/images, then return the selection JSON. Do not solve the task.')
                    if used>=17:notice+=' Finish retrieval now using the evidence already available.'
                    if used>=19:notice+=' This is the last normal request: return final selection JSON now.'
                    content=body.get('system',[])
                    body['system']=content+'\n'+notice if isinstance(content,str) else content+[dict(type='text',text=notice)]
                raw=json.dumps(body).encode();handler.rfile=io.BytesIO(raw)
                handler.headers.replace_header('Content-Length',str(len(raw)))
                try:return original(handler)
                finally:ledger.settle(directory,key)
            def serialized(handler):
                with admission:return bounded(handler)
            self.server.RequestHandlerClass.do_POST=serialized
    return BoundedRelay

def enable(native):
    import guided_actor
    from three_d_rsi.rsi.official_agent import AgentAttemptsExhausted
    from three_d_rsi.rsi.reliability import ResponseFormatError
    from three_d_rsi.rsi.store import write_new
    ActorRelay=guard_relay(native.joined(guided_actor.BaseRelay),5,budget,actor=True)
    # No separate retrieval loop in frozen evaluation.
    original_init=native.BatchAdapter.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        guided_actor.ActorRelay=ActorRelay
    native.BatchAdapter.__init__=init
    # A recovered transport failure must not invalidate a later complete final.
    source=textwrap.dedent(inspect.getsource(guided_actor.actor_session))
    old="if not receipts or any(not r.get('terminal') or not r.get('identity_verified') for r in receipts):\n            raise ValueError('Incomplete generation or wrong model')"
    assert source.count(old)==1
    guided_actor.accept_actor_receipts=native.accept_receipts
    namespace={};exec(compile(source.replace(old,'accept_actor_receipts(receipts)'),__file__+':actor_session','exec'),
        guided_actor.__dict__,namespace)
    guided_actor.actor_session=namespace['actor_session']
    previous_call=native.BatchAdapter.call
    def call(self,role,payload,directory,public=None):
        directory=Path(directory);canonical=root(directory)
        guarded=role=='actor'
        ledger,limit=(budget,5) if role=='actor' else (retrieval_budget,20)
        if guarded and not (directory/'response.json').exists():
            normal,failed,_=ledger.inspect_budget(canonical,recover=True)
            if (canonical/'request_limit.json').exists() or normal>=limit or failed>=4:
                ledger.mark_limit(canonical,'error_retry_limit' if failed>=4 else 'normal_interaction_limit')
                self._cost(directory);raise AgentAttemptsExhausted('Per-role request quota exhausted')
        try:return previous_call(self,role,payload,directory,public)
        except budget.LimitReached:
            self._cost(directory)
            raise AgentAttemptsExhausted('Per-Actor request quota exhausted; original evidence retained') from None
    native.BatchAdapter.call=call
    previous_session=native.BatchAdapter.session
    def session(self,system,payload,folder,public):
        stage=payload.get('stage');actor=stage not in {'retrieve','review'}
        ledger=budget if actor else retrieval_budget
        token=ROLE_KIND.set('actor' if actor else stage)
        if stage=='review':
            try:return previous_session(self,system,payload,folder,public)
            finally:ROLE_KIND.reset(token)
        directory=root(Path(folder).parents[1])
        try:return previous_session(self,system,payload,folder,public)
        except Exception as exc:
            if actor:
                from rsi_verified_final import accept_saved_final
                recovered=accept_saved_final(folder)
                if recovered is not None:return recovered
            if (directory/'request_limit.json').exists():
                path=Path(folder)/'error.json'
                if not path.exists():write_new(path,dict(type='ActorQuotaReached',retained_for_recovery=True))
                raise budget.LimitReached() from None
            if isinstance(exc,(ValueError,FileNotFoundError,ResponseFormatError)):
                ledger.reject_final(directory,folder)
            raise
        finally:ROLE_KIND.reset(token)
    native.BatchAdapter.session=session
