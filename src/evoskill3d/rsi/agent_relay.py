"""Credential-free agent endpoint, restricted to the frozen inference model.

Only this trusted host process holds the upstream credential. Agent namespaces
reach it through a Unix socket, with no host network or private dataset mount.
"""
from contextlib import contextmanager
import hashlib
import http.server
import json
import os
from pathlib import Path
import socketserver
import threading
import time
from urllib.parse import urlsplit


def events(path):
    for line in Path(path).read_text(errors='replace').splitlines():
        if not line.startswith('data:'):continue
        try:yield json.loads(line[5:].strip())
        except ValueError:continue


def audit_response(path, engine, expected):
    models=set();usage=None;terminal=False
    for event in events(path):
        if engine=='codex':
            response=event.get('response') or {}
            if response.get('model'):models.add(response['model'])
            if event.get('type')=='response.completed':
                terminal=response.get('status')=='completed';usage=response.get('usage')
        else:
            message=event.get('message') or {}
            if message.get('model'):models.add(message['model'])
            if isinstance(message.get('usage'),dict):usage={**(usage or {}),**message['usage']}
            if isinstance(event.get('usage'),dict):usage={**(usage or {}),**event['usage']}
            if event.get('type')=='message_stop':terminal=True
    # Claude provider snapshots may append a dated suffix; other aliases are rejected.
    valid=bool(models) and all(m==expected or (engine=='claude' and m.startswith(expected+'-')) for m in models)
    if usage is not None:
        usage=dict(usage)
        if engine=='claude':
            fields=('input_tokens','output_tokens','cache_creation_input_tokens','cache_read_input_tokens')
            if all(type(usage.get(k,0)) is int for k in fields):usage['total_tokens']=sum(usage.get(k,0) for k in fields)
        elif type(usage.get('total_tokens')) is not int and all(type(usage.get(k)) is int for k in ('input_tokens','output_tokens')):
            usage['total_tokens']=usage['input_tokens']+usage['output_tokens']
    return dict(terminal=terminal,identity_verified=valid,returned_models=sorted(models),usage=usage)


class Relay:
    def __init__(self, socket_path, records, *, base_url, api_key, model, engine, proxy=None,
                 max_tokens=128000, max_requests=64, timeout=900, failure_budget=None, failure_limit=6):
        from .transport import validate_base_url
        validate_base_url(base_url)
        self.socket_path=Path(socket_path);self.records=Path(records)
        self.base_url=base_url.rstrip('/');self.key=api_key;self.model=model;self.engine=engine
        self.proxy=proxy;self.max_tokens=max_tokens;self.max_requests=max_requests;self.timeout=timeout
        self.lock=threading.Lock();self.count=0;self.records.mkdir(parents=True,exist_ok=True)
        self.failure_budget=Path(failure_budget) if failure_budget else None
        self.failure_limit=failure_limit
        relay=self
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.0'
            def log_message(self,*args):pass
            def do_GET(self):
                if self.path!='/v1/models':self.send_error(404);return
                body=json.dumps(dict(object='list',data=[dict(id=relay.model,object='model')])).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
            def do_POST(self):
                endpoint=urlsplit(self.path).path
                allowed={'/v1/responses'} if relay.engine=='codex' else {'/v1/messages','/v1/messages/count_tokens'}
                if endpoint not in allowed:
                    with relay.lock:
                        (relay.records/'rejected-path.json').write_text(json.dumps(dict(path=self.path)))
                    self.send_error(403);return
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=64*1024**2:self.send_error(413);return
                raw=self.rfile.read(length)
                try:body=json.loads(raw)
                except ValueError:self.send_error(400);return
                if body.get('model')!=relay.model:
                    with relay.lock:
                        (relay.records/'rejected-model.json').write_text(json.dumps(dict(path=self.path,model=body.get('model'))))
                    self.send_error(403,'Frozen model mismatch');return
                token_key='max_output_tokens' if relay.engine=='codex' else 'max_tokens'
                if not endpoint.endswith('/count_tokens'):
                    current=body.get(token_key,relay.max_tokens)
                    if type(current) is not int or current<1:self.send_error(400);return
                    body[token_key]=min(current,relay.max_tokens)
                with relay.lock:
                    failures=json.loads(relay.failure_budget.read_text())['used'] if relay.failure_budget and relay.failure_budget.exists() else 0
                    if failures>=relay.failure_limit:
                        self.send_error(429,'Durable upstream error budget exhausted');return
                    if relay.count>=relay.max_requests:self.send_error(429,'Agent session request budget exhausted');return
                    index=relay.count;relay.count+=1
                folder=relay.records/f'{index:04d}';folder.mkdir()
                def save(name,value):(folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
                save('request.json',dict(path=self.path,body=body))
                save('started.json',dict(unix=time.time(),model=relay.model,request_hash=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()))
                headers={}
                # Pass protocol/feature headers, never incoming credentials or cookies.
                for key,value in self.headers.items():
                    if key.lower().startswith(('anthropic-','openai-','x-stainless-')):headers[key]=value
                headers.update({'Content-Type':'application/json','User-Agent':'EvoSkill3D-official-agent/1.0.0'})
                if relay.engine=='codex':headers['Authorization']='Bearer '+relay.key
                else:headers.update({'x-api-key':relay.key,'anthropic-version':headers.get('anthropic-version','2023-06-01')})
                suffix=self.path.removeprefix('/v1')
                base=relay.base_url[:-3] if relay.base_url.endswith('/v1') else relay.base_url
                url=base+'/v1'+suffix
                start=time.monotonic();status=None
                try:
                    import httpx
                    with httpx.Client(proxy=relay.proxy,trust_env=False,timeout=httpx.Timeout(relay.timeout,connect=30)) as client:
                        with client.stream('POST',url,headers=headers,json=body) as response:
                            status=response.status_code
                            self.send_response(status)
                            self.send_header('Content-Type',response.headers.get('content-type','application/json'))
                            self.end_headers()
                            with (folder/'response.sse').open('wb') as log:
                                for chunk in response.iter_bytes():
                                    log.write(chunk);log.flush()
                                    self.wfile.write(chunk);self.wfile.flush()
                    audit=audit_response(folder/'response.sse',relay.engine,relay.model)
                    save('receipt.json',dict(http_status=status,seconds=time.monotonic()-start,**audit))
                    if status>=400 or (not endpoint.endswith('/count_tokens') and (not audit['terminal'] or not audit['identity_verified'])):
                        relay.failed()
                except Exception as exc:
                    # Persist only type, never arbitrary exception URLs/headers/secrets.
                    save('receipt.json',dict(http_status=status,seconds=time.monotonic()-start,error_type=type(exc).__name__,terminal=False,identity_verified=False,usage=None))
                    relay.failed()
                    try:self.send_error(502,'Upstream transport failed')
                    except (OSError,ValueError):pass
        class Server(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):
            daemon_threads=True
        self.server=Server(str(self.socket_path),Handler)
        self.socket_path.chmod(0o600)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)

    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=2)
        self.socket_path.unlink(missing_ok=True)

    def receipts(self):
        return [json.loads(p.read_text()) for p in sorted(self.records.glob('*/receipt.json'))]

    def failed(self):
        if self.failure_budget is None:return
        from .store import atomic
        with self.lock:
            used=json.loads(self.failure_budget.read_text())['used'] if self.failure_budget.exists() else 0
            atomic(self.failure_budget,dict(used=used+1,maximum=self.failure_limit))
