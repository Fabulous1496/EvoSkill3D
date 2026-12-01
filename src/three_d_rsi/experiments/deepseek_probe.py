"""Zero-cost, actual CLI/namespace/relay/tools and persistent-budget probe."""
import http.server
import json
from pathlib import Path
import threading


def probe(info,state):
    import boot,native,frozen_guard
    from three_d_rsi.rsi.store import atomic
    from PIL import Image
    requests=[];errors=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_POST(self):
            try:
                self.respond()
            except Exception as exc:
                errors.append(type(exc).__name__+': '+str(exc))
                self.send_error(400,'Offline fixture assertion failed')
        def respond(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            assert body['model']==boot.MODEL and body['max_tokens']==128000
            assert body['thinking']['type']=='enabled' and body['output_config']['effort']=='high'
            index=len(requests)-1
            expected=[1,1,2,3,4,5,5][index]
            notice=body['messages'][-1]['content'][-1]['text']
            assert f'CURRENT NORMAL ROUND {expected}/5' in notice
            assert notice in json.dumps(body['system'],ensure_ascii=False)
            assert '/input/library' not in json.dumps(body['messages'][0])
            if index==0:
                self.send_response(503);self.send_header('Content-Type','application/json');self.end_headers()
                self.wfile.write(b'{"type":"error","error":{"type":"api_error","message":"fixture transient"}}')
                return
            check=(
                "test ! -e /input/library && test ! -e /input/skills && test ! -e /key "
                "&& test ! -e /input/gt.json "
                "&& test -f /reference/blender-python/index.html "
                "&& python3 -c 'import importlib.util,numpy,PIL,scipy,cv2,skimage,trimesh,shapely; "
                "assert importlib.util.find_spec(\"bpy\") is None' && echo ISOLATION_MANUAL_TOOLS_OK"
            )
            steps=[('read',dict(file_path='/input/instruction.txt')),
                   ('bash',dict(description='Check isolated inputs and offline reference tools',command=check)),
                   ('read',dict(file_path='/input/cameras.json')),
                   ('read',dict(file_path='/input/view.png'))]
            final=index>=5
            if final:
                assert body.get('tool_choice')=={'type':'none'}
                if index==5:
                    assert 'ISOLATION_MANUAL_TOOLS_OK' in json.dumps(body)
                block=dict(type='text',text='')
                text=('<｜｜DSML｜｜ calls>no complete Python</｜｜DSML｜｜ calls>' if index==5 else
                      'import bpy\nbpy.ops.mesh.primitive_cube_add()\n</parameter>\n</function>')
                delta=dict(type='text_delta',text=text)
            else:
                assert body.get('tools') and body.get('tool_choice')!={'type':'none'}
                name,args=steps[index-1]
                block=dict(type='tool_use',id='fixture-'+str(index),name=name,input={})
                delta=dict(type='input_json_delta',partial_json=json.dumps(args))
            events=[dict(type='message_start',message=dict(id='fixture-'+str(index),type='message',role='assistant',
                        model=boot.MODEL,content=[],usage=dict(input_tokens=10,output_tokens=0))),
                    dict(type='content_block_start',index=0,content_block=block),
                    dict(type='content_block_delta',index=0,delta=delta),dict(type='content_block_stop',index=0),
                    dict(type='message_delta',delta=dict(stop_reason='end_turn' if final else 'tool_use'),usage=dict(output_tokens=10)),
                    dict(type='message_stop')]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for e in events:
                self.wfile.write(('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n').encode());self.wfile.flush()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        out=state/'offline-probe'
        assert not out.exists(),'Keep preflight evidence; do not rerun into its state'
        public=out/'public';public.mkdir(parents=True)
        Image.new('RGB',(32,32),'red').save(public/'view.png')
        (public/'instruction.txt').write_text('Offline fixture only; no private data.')
        atomic(public/'cameras.json',dict(cameras=[dict(image='view.png')]))
        adapter=native.BatchAdapter('http://127.0.0.1:'+str(server.server_port),'fixture-only',info)
        directory=out/'actor'
        payload=dict(instruction='Offline fixture',harness_limits={'normal_model_requests':5,'error_retries':3})
        answer=adapter.call('actor',payload,directory,public)
        assert not errors,errors
        assert answer['code']=='import bpy\nbpy.ops.mesh.primitive_cube_add()\n'
        assert len(requests)==7
        assert frozen_guard.budget.inspect_budget(directory)==(5,2,0)
        assert adapter.call('actor',payload,directory,public)==answer and len(requests)==7
        assert not frozen_guard.budget.reserve(directory,'agent_attempts/03/wire/0000')[0]
        assert all(not (p/'input/library').exists() and not (p/'input/skills').exists()
                   for p in (directory/'agent_attempts').iterdir())
        return dict(status='passed',paid_api_calls=0,normal_requests=5,error_attempts=2,local_requests=7,
                    actual_official_cli=True,python_image_tools=True,blender_manual=True,
                    no_blender_runtime=True,no_gt_or_host_project=True,no_library_or_skills=True,
                    final_turn_tools_disabled=True,sixth_normal_request_blocked=True,
                    normal_budget_shared_across_restarts=True,format_retry_preserves_prior_tool_budget=True,
                    cache_reused_without_calls=True,xml_closing_tag_parser_preserves_code=True,
                    round_sequence=[1,1,2,3,4,5,5],evidence=str(out))
    finally:
        server.shutdown();server.server_close();thread.join()
