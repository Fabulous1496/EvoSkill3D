"""Offline real-CLI probe for the five-turn frozen Agent. Never reads API keys."""
import contextlib
import http.server
import json
from pathlib import Path
import tempfile
import threading


def probe(info):
    import boot,native,frozen_integrated,frozen_guard
    from three_d_rsi.rsi.store import atomic
    from three_d_rsi.rsi.registry import seed_bundle
    from three_d_rsi.rsi.access import visible_bundle,policy
    from PIL import Image
    bundle=seed_bundle()
    for domain in ['S1','S2']:
        key='fixture_'+domain
        bundle['skills'][key]=dict(skill_id=key,home_library=domain,parent_id=domain,kind='skill',
            title='fixture',method='fixture',conditions='fixture',counterexamples='',code='x=1\n',
            dependencies=[],evidence_refs=['fixture'])
    visible,_=visible_bundle(bundle,policy(dict(disabled_trees=['S2','S3','S4','S5'])))
    requests=[];errors=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            try:self.respond()
            except Exception as exc:
                errors.append(type(exc).__name__+': '+str(exc))
                self.send_error(400,'Offline fixture assertion failed')
        def respond(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(body)
            assert body['model']==boot.MODEL and body['max_tokens']==128000
            assert body['output_config']['effort']=='high' and 'at most 5 normal' in json.dumps(body)
            index=len(requests)-1
            expected_round=[1,1,2,3,4,5,5][index]
            notice=body['messages'][-1]['content'][-1]['text']
            assert f'CURRENT NORMAL ROUND {expected_round}/5' in notice
            assert f'{5-expected_round} normal model rounds remain' in notice
            assert '最多5轮' in notice and '不存在第6轮' in notice
            assert notice in json.dumps(body['system'],ensure_ascii=False)
            if expected_round==5:assert 'FINAL SUBMISSION DEADLINE' in notice
            if index==0:
                self.send_response(503);self.send_header('Content-Type','application/json');self.end_headers()
                self.wfile.write(b'{"type":"error","error":{"type":"api_error","message":"local fixture transient"}}');return
            steps=[('read',dict(file_path='/input/library/catalog-000.json')),
                ('bash',dict(description='Check frozen skills and manual',command='test -f /input/skills/fixture_S1.py && test ! -e /input/skills/fixture_S2.py && test ! -e /input/library/nodes/S2.json && test ! -e /key && test -d /reference/blender-python && python3 -c \'import numpy, PIL, scipy, cv2, skimage, trimesh, shapely; assert numpy.__version__==\"2.2.6\"\' && python -c \'import numpy\' && /python/bin/python3 -c \'import PIL\' && echo MASK_MANUAL_OK')),
                ('read',dict(file_path='/input/library/graph.json')),
                ('read',dict(file_path='/input/library/nodes/fixture_S1.json'))]
            final=index>=5
            if not final:
                assert body.get('tools') and body.get('tool_choice')!={'type':'none'}
                name,args=steps[index-1];block=dict(type='tool_use',id='read-'+str(index),name=name,input={})
                delta=dict(type='input_json_delta',partial_json=json.dumps(args))
            else:
                assert body.get('tools') and body.get('tool_choice')!={'type':'none'}
                if index==5:assert 'MASK_MANUAL_OK' in json.dumps(body)
                block=dict(type='text',text='');delta=dict(type='text_delta',text=('<｜｜DSML｜｜ calls>not a Python submission</｜｜DSML｜｜ calls>' if index==5 else 'import bpy\nx=1\n</parameter>\n</invoke>\n</function>\n</parameter>\n</｜｜DSML｜｜ calls>'))
            events=[dict(type='message_start',message=dict(id='fixture-'+str(index),type='message',role='assistant',model=boot.MODEL,content=[],usage=dict(input_tokens=10,output_tokens=0))),
                dict(type='content_block_start',index=0,content_block=block),dict(type='content_block_delta',index=0,delta=delta),
                dict(type='content_block_stop',index=0),dict(type='message_delta',delta=dict(stop_reason='end_turn' if final else 'tool_use'),usage=dict(output_tokens=10)),dict(type='message_stop')]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for event in events:self.wfile.write(('event: '+event['type']+'\ndata: '+json.dumps(event)+'\n\n').encode());self.wfile.flush()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    token=frozen_integrated.LIBRARY.set(visible)
    try:
        boot.REPORT.mkdir(parents=True,exist_ok=True)
        with contextlib.nullcontext(tempfile.mkdtemp(prefix='frozen-native-probe-',dir=boot.REPORT)) as tmp:
            out=Path(tmp);public=out/'public';public.mkdir()
            Image.new('RGB',(32,32),'red').save(public/'view.png')
            atomic(public/'cameras.json',dict(cameras=[dict(image='view.png')]))
            adapter=native.BatchAdapter('http://127.0.0.1:'+str(server.server_port),'fixture-only',info)
            directory=out/'actor';payload=dict(instruction='Offline fixture',skill_context={},round=1,previous=None)
            answer=adapter.call('actor',payload,directory,public)
            assert not errors,errors
            assert answer['code']=='import bpy\nx=1\n' and len(requests)==7
            assert frozen_guard.budget.inspect_budget(directory)==(5,2,0)
            count=len(requests)
            assert adapter.call('actor',payload,directory,public)==answer and len(requests)==count
            assert not frozen_guard.budget.reserve(directory,'retries/01/agent_attempts/00/wire/0000')[0]
            return dict(status='passed',paid_api_calls=0,local_requests=len(requests),normal=5,failed=2,format_rejection_recovered=True,xml_tail_recovered=True,
                official_native_tools=True,masked_library=True,manual_available=True,
                sixth_request_blocked=True,cache_reused=True,python_aliases_and_all_tools_imported=True,final_turn_tools_retained=True,latest_message_countdown_verified=True,round_sequence=[1,1,2,3,4,5,5])
    finally:
        frozen_integrated.LIBRARY.reset(token);server.shutdown();server.server_close();thread.join()
