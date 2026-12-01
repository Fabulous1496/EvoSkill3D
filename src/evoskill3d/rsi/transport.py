"""Single-attempt chat-completions transport using Python's standard library."""
import json
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from urllib.request import Request,ProxyHandler,build_opener
from urllib.error import HTTPError,URLError


class UnresolvedAPIRequest(RuntimeError):
    """The provider may have received the request, so it must never be retried."""


def rate_limit_delay(headers, attempt):
    value = headers.get('Retry-After') if headers else None
    delay = None
    if value:
        try:
            delay = float(value)
        except (TypeError, ValueError):
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                delay = (date - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                pass
    if delay is None:
        delay = min(30.0, 2.0 ** attempt)
    delay = min(60.0, max(0.0, delay))
    return delay + random.uniform(0.0, min(1.0, max(0.1, delay * 0.1)))


def validate_base_url(base):
    u=urlsplit(base)
    if u.scheme not in {'https','http'} or not u.netloc or u.username or u.password or u.query or u.fragment:
        raise ValueError('Use an HTTP(S) API base URL without embedded credentials, query or fragment')


def api_request(base,key,path,payload,timeout=600,stream_path=None,proxy=None):
    validate_base_url(base)
    if path!='chat/completions':raise ValueError('Unsupported API operation')
    request=Request(base.rstrip('/')+'/'+path,data=json.dumps(payload).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','Accept':'text/event-stream',
                 'User-Agent':'Mozilla/5.0'},method='POST')
    # None honors standard proxy environment; an explicit URL configures both schemes.
    # An explicit API route must take precedence over download-oriented NO_PROXY.
    # Keep this local to the opener; do not change the process or worker environment.
    class ExplicitProxy(ProxyHandler):
        def proxy_open(self,req,proxy_url,proxy_type):
            target=urlsplit(proxy_url)
            if target.scheme not in {'http','https'} or not target.netloc or target.username or target.password:
                raise ValueError('Use an HTTP(S) proxy without embedded credentials')
            req.set_proxy(target.netloc,target.scheme)
            return None
    handler=ProxyHandler() if proxy is None else ExplicitProxy({'http':proxy,'https':proxy})
    opener=build_opener(handler)
    for attempt in range(6):
        try:
            response=opener.open(request,timeout=timeout)
            break
        except HTTPError as exc:
            if exc.code == 429 and attempt < 5:
                delay = rate_limit_delay(exc.headers, attempt)
                exc.close()
                time.sleep(delay)
                continue
            raise RuntimeError('Model API returned HTTP '+str(exc.code)) from None
        except URLError:
            raise UnresolvedAPIRequest('Model API connection failed; unresolved attempt is not retried') from None
    with response:
        if 'text/event-stream' not in response.headers.get('Content-Type',''):
            data=response.read(64*1024**2+1)
            if len(data)>64*1024**2:raise ValueError('API response budget exceeded')
            return json.loads(data)
        chunks=[];reasoning_chunks=[];usage=None;finish=None;size=0;event=[]
        log=open(stream_path,'x',encoding='utf-8') if stream_path is not None else None
        def consume(lines):
            nonlocal usage,finish
            if not lines:return
            raw='\n'.join(lines)
            if raw=='[DONE]':return
            item=json.loads(raw)
            if log:log.write(json.dumps(item,ensure_ascii=False)+'\n');log.flush()
            if 'error' in item:raise RuntimeError('Model API stream reported an error')
            if item.get('usage') is not None:usage=item['usage']
            for choice in item.get('choices',[]):
                if choice.get('index',0)!=0:continue
                content=choice.get('delta',{}).get('content')
                if isinstance(content,str):chunks.append(content)
                reasoning=choice.get('delta',{}).get('reasoning_content')
                if isinstance(reasoning,str):reasoning_chunks.append(reasoning)
                if choice.get('finish_reason') is not None:finish=choice['finish_reason']
        try:
            for line in response:
                size+=len(line)
                if size>64*1024**2:raise ValueError('API response budget exceeded')
                value=line.decode('utf-8').rstrip('\r\n')
                if not value:consume(event);event=[]
                elif value.startswith('data:'):event.append(value[5:].lstrip(' '))
            consume(event)
        finally:
            if log:log.close()
    message={'role':'assistant','content':''.join(chunks)}
    if reasoning_chunks:message['reasoning_content']=''.join(reasoning_chunks)
    return {'choices':[{'index':0,'finish_reason':finish,'message':message}],'usage':usage}
