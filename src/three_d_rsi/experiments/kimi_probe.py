"""Zero-cost real official CLI fixture with native tools and restart budgets."""
import http.server
import json
from pathlib import Path
import threading


def probe(runtime, state):
    import frozen_budget as budget
    from . import kimi_harness as harness
    from PIL import Image
    requests, errors = [], []
    code = 'import bpy\nbpy.ops.mesh.primitive_cube_add()'
    check = (
        "test ! -e /key && test ! -e /input/gt.json "
        "&& test ! -e /input/library && test ! -e /input/skills "
        "&& test -f /reference/blender-python/index.html "
        "&& python3 -c 'import importlib.util,numpy,PIL,scipy,cv2,skimage,trimesh,shapely,socket; "
        "assert importlib.util.find_spec(\"bpy\") is None; "
        "assert PIL.Image.open(\"/input/view.png\").size == (32,32); "
        "assert not any(x.startswith(\"sk-\") for x in __import__(\"os\").environ.values()); "
        "connection=socket.socket(); connection.settimeout(1); "
        "assert connection.connect_ex((\"1.1.1.1\",443)) != 0' && echo ISOLATION_MANUAL_TOOLS_OK"
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_POST(self):
            try:
                self.respond()
            except Exception as error:
                errors.append(type(error).__name__ + ': ' + str(error))
                self.send_error(400, 'Offline fixture assertion failed')

        def respond(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            index = len(requests)-1
            expected = [1, 1, 2, 3, 4, 5, 5][index]
            assert self.path == '/v1/chat/completions'
            assert body['model'] == harness.MODEL and body['max_tokens'] == 128000
            assert body['thinking']['type'] == 'enabled' and body['thinking']['effort'] == 'high'
            assert body['reasoning_effort'] == 'high'
            assert f'CURRENT NORMAL ROUND {expected}/5' in body['messages'][0]['content']
            assert {tool['function']['name'] for tool in body['tools']} == set(harness.TOOLS)
            assert 'Available skills' not in json.dumps(body['messages'])
            assert any(part['type'] == 'image_url' for message in body['messages'] if message['role']=='user'
                       for part in message['content'] if isinstance(message['content'], list))
            if index == 0:
                self.send_response(503)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"fixture transient failure"}}')
                return
            if index == 3:
                assert 'ISOLATION_MANUAL_TOOLS_OK' in json.dumps(body)
            if index < 5:
                steps = [('Read', {'path': '/input/instruction.txt'}),
                         ('Bash', {'command': check, 'description': 'Check isolation and image tools'}),
                         ('Read', {'path': '/input/cameras.json'}),
                         ('Read', {'path': '/input/view.png'})]
                name, arguments = steps[index-1]
                delta = dict(tool_calls=[dict(index=0, id=f'fixture-{index}', type='function',
                    function=dict(name=name, arguments=json.dumps(arguments)))])
                finish = 'tool_calls'
                assert body.get('tool_choice') != 'none'
            else:
                assert body.get('tool_choice') == 'none'
                delta = dict(content='No complete program' if index == 5 else code)
                finish = 'stop'
            events = [dict(id=f'fixture-{index}', object='chat.completion.chunk', model=harness.MODEL,
                           choices=[dict(index=0, delta=dict(role='assistant', **delta), finish_reason=None)]),
                      dict(id=f'fixture-{index}', object='chat.completion.chunk', model=harness.MODEL,
                           choices=[dict(index=0, delta={}, finish_reason=finish)],
                           usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20))]
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for event in events:
                self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out = Path(state)/'offline-probe'
        assert not out.exists(), 'Preserve prior fixture evidence; use a separate development fixture directory'
        public = out/'public'
        public.mkdir(parents=True)
        Image.new('RGB', (32,32), 'red').save(public/'view.png')
        (public/'instruction.txt').write_text('Offline fixture, public inputs only.')
        harness.save(public/'cameras.json', dict(cameras=[dict(image='view.png')]))
        adapter = harness.Adapter(runtime, f'http://127.0.0.1:{server.server_port}/v1', 'fixture-only')
        directory = out/'actor'
        answer = adapter.call(directory, public)
        assert not errors, errors
        assert answer is not None and answer['code'] == code
        events = [json.loads(line) for path in directory.glob('agent_attempts/*/events.jsonl')
                  for line in path.read_text().splitlines() if line.strip().startswith('{')]
        tool_events = [event for event in events if event.get('role') == 'tool']
        assert len(tool_events) == 4 and not any('Invalid args' in str(event) for event in tool_events)
        assert 'Offline fixture, public inputs only.' in str(tool_events[0])
        assert 'ISOLATION_MANUAL_TOOLS_OK' in str(tool_events[1])
        assert 'view.png' in str(tool_events[2])
        assert 'image' in str(tool_events[3]).lower()
        assert len(requests) == 7
        assert budget.inspect_budget(directory) == (5,2,0)
        assert adapter.call(directory, public) == answer and len(requests) == 7
        assert not budget.reserve(directory, 'agent_attempts/04/wire/0000')[0]
        return dict(status='passed', paid_api_calls=0, actual_official_cli=True, cli_version=harness.VERSION,
                    local_requests=7, normal_requests=5, error_attempts=2, round_sequence=[1,1,2,3,4,5,5],
                    official_native_tools=True, python_image_geometry_tools=True, blender_manual=True,
                    no_blender_runtime=True, no_gt_or_host_home=True, no_tool_network=True,
                    no_skills_or_subagents=True, fifth_normal_tools_disabled=True,
                    sixth_normal_request_blocked=True, persistent_budget_across_sessions=True,
                    format_retry_preserves_normal_budget=True, cache_reused_without_calls=True,
                    evidence=str(out))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
