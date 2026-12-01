"""Real official CLI fixture against loopback SSE; never calls the paid endpoint."""
import boot
import http.server
import json
from pathlib import Path
import threading
import time
from PIL import Image
from three_d_rsi.rsi.store import atomic, read
from three_d_rsi.rsi.registry import seed_bundle
from memory import context
from native import BatchAdapter


def native_probe(info):
    out=boot.REPORT/('native-fixture-'+str(time.time_ns()));out.mkdir(parents=True)
    requests=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*_): pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            actor=body['max_tokens']==128000
            assert self.path=='/v1/messages' and body['model']==boot.MODEL
            assert body['output_config']['effort']=='high' and body['thinking']['type']=='enabled'
            assert body['max_tokens'] in (32768,128000)
            if actor: assert not body.get('tools') and body['tool_choice']==dict(type='none')
            requests.append(body);index=len(requests)-1
            cases=[('read',dict(file_path='/input/payload.json')),
                ('bash',dict(command="python3 -c 'import PIL,numpy,scipy,cv2,skimage,trimesh,shapely; print(\"TOOLS_OK\")' && test ! -e /key && test ! -e /input/gt.npz && test -n \"$(find /reference/blender-python -name mathutils.geometry.html -print -quit)\" && echo ISOLATION_OK")),
                ('read_image',dict(file_path='/input/evidence/reference.jpg'))]
            text=actor or index>=len(cases)
            name,args=cases[index] if not text else (None,None)
            answer=dict(action='wait',reason='fixture verified',seeds=[],queries=[],graph_paths=[],guidance='Fixture')
            final='print("native Actor fixture")\n' if actor else json.dumps(answer)
            block=dict(type='text',text='') if text else dict(type='tool_use',id=f'tool-{index}',name=name,input={})
            events=[('message_start',dict(type='message_start',message=dict(id=f'fixture-{index}',type='message',role='assistant',model=boot.MODEL,content=[],stop_reason=None,stop_sequence=None,usage=dict(input_tokens=10,output_tokens=0)))),
                ('content_block_start',dict(type='content_block_start',index=0,content_block=block)),
                ('content_block_delta',dict(type='content_block_delta',index=0,delta=dict(type='text_delta',text=final) if text else dict(type='input_json_delta',partial_json=json.dumps(args)))),
                ('content_block_stop',dict(type='content_block_stop',index=0)),
                ('message_delta',dict(type='message_delta',delta=dict(stop_reason='end_turn' if text else 'tool_use',stop_sequence=None),usage=dict(output_tokens=10))),
                ('message_stop',dict(type='message_stop'))]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for event,data in events:
                self.wfile.write(('event: '+event+'\ndata: '+json.dumps(data)+'\n\n').encode());self.wfile.flush()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    evidence=out/'evidence';evidence.mkdir();Image.new('RGB',(64,64),'red').save(evidence/'reference.jpg')
    try:
        adapter=BatchAdapter('http://127.0.0.1:'+str(server.server_port),'fixture-only',info)
        payload=dict(stage='retrieve',instruction='Fixture only, no scientific result',read_only=True)
        answer=adapter.batch_call(payload,out/'evolver',seed_bundle(),evidence)
        assert answer['reason']=='fixture verified' and len(requests)==4
        assert all(s in json.dumps(requests[-1]) for s in ['TOOLS_OK','ISOLATION_OK'])
        assert adapter.batch_call(payload,out/'evolver',seed_bundle(),evidence)==answer and len(requests)==4
        patch=read(out/'evolver/agent_attempts/00/input/patch.yml')
        assert next(p['config'] for p in patch if p['id']=='compaction-basic')['thresholdRatio']==.55
        public=out/'actor-public';public.mkdir();Image.new('RGB',(64,64),'red').save(public/'red.png')
        atomic(public/'cameras.json',dict(cameras=[dict(image='red.png')]))
        answer=adapter.call('actor',dict(instruction='Code-only fixture',skill_context=context(seed_bundle(),[])),out/'actor',public)
        assert answer['code']=='print("native Actor fixture")' and len(requests)==5
        assert 'base64' in json.dumps(requests[-1])
    finally: server.shutdown();server.server_close();thread.join()
    result=dict(status='passed',fixture_requests=len(requests),paid_api_calls=0,
        native_tools=3,actor_code_only=True,actor_max_tokens=128000,evolver_max_tokens=32768,
        high=True,compaction_config_loaded=True,overflow_compaction_exercised=False)
    atomic(out/'result.json',result)
    return result
