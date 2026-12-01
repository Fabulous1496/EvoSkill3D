import http.server
import json
from pathlib import Path
import threading

from PIL import Image
from three_d_rsi.rsi.official_agent import AgentAttemptsExhausted
from three_d_rsi.rsi.registry import seed_bundle
from three_d_rsi.rsi.store import atomic, read, write_new
import memory

from .adapter import CodexAdapter, TEST_LIBRARY, TEST_LIMITS, TRAIN_LIMITS
from .budget import inspect_budget
from .paths import MODEL

CODE = 'import bpy\nbpy.ops.mesh.primitive_cube_add(size=1)\n'


def stream(text=None, command=None, serial=1):
    response = dict(id=f'resp_fixture_{serial}', object='response', created_at=1, model=MODEL,
                    status='in_progress', output=[], error=None, incomplete_details=None)
    if command is not None:
        invocation = 'text(await tools.exec_command(' + json.dumps(dict(cmd=command, max_output_tokens=1200)) + '));'
        item = dict(type='custom_tool_call', name='exec', namespace='functions', call_id=f'call_{serial}',
                    id=f'fc_{serial}', input=invocation,
                    status='completed')
        return [dict(type='response.created', response=response),
                dict(type='response.output_item.added', output_index=0,
                     item=dict(item, input='', status='in_progress')),
                dict(type='response.custom_tool_call_input.delta', output_index=0,
                     item_id=item['id'], delta=invocation),
                dict(type='response.custom_tool_call_input.done', output_index=0,
                     item_id=item['id'], input=invocation),
                dict(type='response.output_item.done', output_index=0, item=item),
                dict(type='response.completed', response=dict(response, status='completed', output=[item],
                    usage=dict(input_tokens=100, output_tokens=20, total_tokens=120)))]
    item = dict(id=f'msg_{serial}', type='message', role='assistant', status='completed',
                content=[dict(type='output_text', text=text, annotations=[])])
    return [dict(type='response.created', response=response),
            dict(type='response.output_item.added', output_index=0, item=dict(item, status='in_progress', content=[])),
            dict(type='response.content_part.added', output_index=0, content_index=0,
                 item_id=item['id'], part=dict(type='output_text', text='', annotations=[])),
            dict(type='response.output_text.delta', output_index=0, content_index=0, item_id=item['id'], delta=text),
            dict(type='response.output_text.done', output_index=0, content_index=0, item_id=item['id'], text=text),
            dict(type='response.content_part.done', output_index=0, content_index=0,
                 item_id=item['id'], part=item['content'][0]),
            dict(type='response.output_item.done', output_index=0, item=item),
            dict(type='response.completed', response=dict(response, status='completed', output=[item],
                 usage=dict(input_tokens=100, output_tokens=20, total_tokens=120)))]


def seed_receipts(directory, count):
    for index in range(count):
        folder = directory / 'agent_attempts/offline-history/wire' / f'{index:04d}'
        write_new(folder / 'started.json', dict(offline_fixture=True))
        write_new(folder / 'receipt.json', dict(http_status=200, terminal=True, identity_verified=True))


def native_fixture(output, runtime, environment, identity):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    public = output / 'public'
    public.mkdir()
    Image.new('RGB', (24, 24), 'red').save(public / 'view.png')
    atomic(public / 'cameras.json', dict(cameras=[dict(image='view.png')]))
    (public / 'instruction.txt').write_text('Fixture cube')
    evidence = output / 'evidence'
    evidence.mkdir()
    Image.new('RGB', (24, 24), 'red').save(evidence / 'reference.jpg')
    hits, errors = [], []
    mode = ['train']
    bundle = seed_bundle()
    payload = dict(instruction='Reconstruct fixture cube', round=1,
                   skill_context=memory.context(bundle, []), previous=None)
    command = ("python3 -c \"import sys,json,pathlib,PIL,numpy,scipy,cv2,skimage,trimesh,shapely; "
               "assert not pathlib.Path('/host').exists(); "
               "assert not pathlib.Path('/input/gt.npz').exists(); "
               "assert pathlib.Path('/input/library/graph.json').is_file(); "
               "assert pathlib.Path('/reference/agent-tools/README.md').is_file(); "
               "assert pathlib.Path('/reference/blender-python').is_dir(); print('ISOLATION_TOOLS_OK')\"")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                hits.append(dict(mode=mode[0], body=body))
                assert body['model'] == MODEL
                assert body['reasoning']['effort'] == 'high'
                assert body['max_output_tokens'] == (32768 if mode[0].startswith('evolver') else 128000)
                count = sum(row['mode'] == mode[0] for row in hits)
                if mode[0] in {'error_recover', 'all_errors'} and (mode[0] == 'all_errors' or count <= 2):
                    self.send_response(503)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"offline fixture"}}')
                    return
                if mode[0] == 'train':
                    assert not body.get('tools') and body['tool_choice'] == 'none'
                    assert not any(item.get('type') == 'additional_tools' for item in body['input'])
                    assert 'input_image' in json.dumps(body)
                tool = mode[0] in {'evolver', 'loop'} and (count == 1 or mode[0] == 'loop')
                if tool:
                    tools = body.get('tools', []) + [tool for item in body.get('input', [])
                        if item.get('type') == 'additional_tools' for tool in item['tools']]
                    assert any(row.get('name') == 'functions' for row in tools), tools
                text = json.dumps(dict(action='wait', reason='No learned skill yet', seeds=[], queries=[],
                                       graph_paths=[], guidance='Use supplied calibrated views')) if mode[0].startswith('evolver') else CODE
                events = stream(text=text, command=command if tool else None, serial=len(hits))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for event in events:
                    self.wfile.write(('event: ' + event['type'] + '\ndata: ' + json.dumps(event) + '\n\n').encode())
                    self.wfile.flush()
            except Exception as exc:
                errors.append(dict(type=type(exc).__name__, message=str(exc)[:1000]))
                raise

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def adapter():
        return CodexAdapter(f'http://127.0.0.1:{server.server_port}/v1', 'offline-fixture',
                            runtime, environment, identity)

    results = []
    try:
        answer = adapter().call('actor', payload, output / 'train', public)
        assert answer['code'] == CODE.strip()
        assert inspect_budget(output / 'train', TRAIN_LIMITS) == (1, 0)
        results.append('training: one response, code-only, image, model/high/128000')
        mode[0] = 'evolver'
        retrieve = dict(stage='retrieve', instruction='Select fixture skills', read_only=False)
        assert adapter().batch_call(retrieve, output / 'evolver', bundle, evidence)['queries'] == []
        events = (output / 'evolver/agent_attempts/00/events.jsonl').read_text()
        completed = [json.loads(line).get('item', {}) for line in events.splitlines()
                     if json.loads(line).get('type') == 'item.completed']
        assert any(row.get('exit_code') == 0 and 'ISOLATION_TOOLS_OK' in row.get('aggregated_output', '')
                   for row in completed), events[-4000:]
        results.append('Evolver: native tool loop, Python tools/manual, isolation, high/32768')
        mode[0] = 'evolver_last'
        directory = output / 'evolver_last'
        for index in range(23):
            folder = directory / 'agent_attempts/00/wire' / f'history-{index:04d}'
            write_new(folder / 'started.json', dict(offline_fixture=True))
            write_new(folder / 'receipt.json', dict(http_status=200, terminal=True, identity_verified=True))
        assert adapter().batch_call(retrieve, directory, bundle, evidence)['queries'] == []
        from .adapter import EVOLVER_LIMITS
        assert inspect_budget(directory / 'agent_attempts/00', EVOLVER_LIMITS) == (24, 0)
        results.append('Evolver: 24th final response within per-session request limit')
        mode[0] = 'eighth'
        directory = output / 'eighth'
        seed_receipts(directory, 7)
        token = TEST_LIBRARY.set(bundle)
        try:
            answer = adapter().call('actor', payload, directory, public)
            assert answer['code'] == CODE.strip()
            assert inspect_budget(directory, TEST_LIMITS) == (8, 0)
            last = hits[-1]['body']
            assert (last.get('tools') or any(item.get('type') == 'additional_tools' for item in last['input']))
            assert 'LAST normal request' in last['instructions']
            count = len(hits)
            assert adapter().call('actor', payload, directory, public) == answer and len(hits) == count
            results.append('test: eighth final response, tools retained, durable cached result')
            for case in ('error_recover', 'all_errors', 'loop'):
                mode[0] = case
                directory = output / case
                try:
                    answer = adapter().call('actor', payload, directory, public)
                    assert case == 'error_recover' and answer['code'] == CODE.strip()
                except AgentAttemptsExhausted:
                    assert case in {'all_errors', 'loop'}
                expected = (1, 2) if case == 'error_recover' else (0, 3) if case == 'all_errors' else (8, 0)
                assert inspect_budget(directory, TEST_LIMITS) == expected
                if case != 'error_recover':
                    count = len(hits)
                    try:
                        adapter().call('actor', payload, directory, public)
                    except AgentAttemptsExhausted:
                        pass
                    else:
                        raise AssertionError('Exhausted request budget reopened')
                    assert len(hits) == count
                results.append(f'test: {case} durable counts={expected}')
        finally:
            TEST_LIBRARY.reset(token)
        assert not errors, errors
        result = dict(status='passed', paid_api_calls=0, local_requests=len(hits), checks=results)
        atomic(output / 'validation.json', result)
        return result
    finally:
        atomic(output / 'provider_summary.json', dict(local_requests=len(hits), errors=errors,
            modes=[row['mode'] for row in hits]))
        server.shutdown()
        server.server_close()
        thread.join()
