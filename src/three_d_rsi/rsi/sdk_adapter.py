"""Official OpenAI SDK Responses adapter with explicit routing and no retries."""
import json
import threading
from .adapters import ChatAdapter
from .responses_stream import consume
from .store import digest,write_new

class ResponsesTransport:
    def __init__(self,reasoning_effort):
        self.reasoning_effort=reasoning_effort
        self._local=threading.local()

    @property
    def last_usage(self):
        return getattr(self._local,'last_usage',None)

    def api_request(self,base,key,endpoint,request,*,timeout,stream_path,proxy=None):
        import httpx
        from openai import OpenAI
        messages=request['messages'];system=messages[0]['content'];content=[dict(type='input_text',text='Return only a JSON object matching the requested schema.')]
        for item in messages[1]['content']:
            if item['type']=='text':content.append(dict(type='input_text',text=item['text']))
            elif item['type']=='image_url':content.append(dict(type='input_image',image_url=item['image_url']['url'],detail=item['image_url'].get('detail','high')))
            else:raise ValueError('Unsupported model input')
        payload=dict(model=request['model'],instructions=system,input=[dict(role='user',content=content)],
            max_output_tokens=request['max_tokens'],reasoning={'effort':self.reasoning_effort},store=False,stream=True,
            text={'format':{'type':'json_object'}})
        self._local.last_usage=None
        def usage(value):self._local.last_usage=value
        write_new(stream_path.parent/'sdk_request.json',dict(request_hash=digest(payload),api_format='responses',
            model=request['model'],reasoning_effort=self.reasoning_effort,max_output_tokens=request['max_tokens'],store=False,max_retries=0,trust_env=False))
        with OpenAI(base_url=base,api_key=key,max_retries=0,timeout=timeout,
            default_headers={'User-Agent':'Mozilla/5.0'},http_client=httpx.Client(proxy=proxy,trust_env=False,timeout=timeout)) as client:
            with stream_path.open('x') as log:result=consume(client,payload,log,usage)
        return dict(choices=[dict(finish_reason=result['finish_reason'],message={'content':result['text']})],
            usage=result['usage'],response_status=result['response_status'],returned_models=result['returned_models'],api_format='responses',provider_error=result.get('provider_error'))

class ResponsesAdapter(ChatAdapter):
    def __init__(self,base_url,model,max_tokens=128000,timeout=600,proxy=None,reasoning_effort='high'):
        super().__init__(base_url,model,max_tokens,timeout,proxy)
        if reasoning_effort not in {'none','low','medium','high','xhigh','max'}:raise ValueError('Unsupported reasoning effort')
        self.reasoning_effort=reasoning_effort;self.api_format='responses'
        self.transport=ResponsesTransport(reasoning_effort)
