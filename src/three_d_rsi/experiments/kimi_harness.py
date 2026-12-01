"""Official Kimi Code CLI, isolated native tools and persistent host relay."""
import base64
import copy
import hashlib
import http.server
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

MODEL = 'kimi-k3.1-pro'
VERSION = '2.6.1'
TOOLS = ['Bash', 'Read', 'Write', 'Edit', 'Glob', 'Grep']
from .deepseek_harness import PUBLIC_INSTRUCTION, PROMPT
from .response_code import extract_code, SubmissionFormatError


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def save(path, value):
    from three_d_rsi.rsi.store import atomic
    atomic(Path(path), value)


def public_images(public):
    cameras = read(Path(public) / 'cameras.json')
    rows = cameras if isinstance(cameras, list) else cameras['cameras']
    images = []
    for camera in rows:
        name = camera['image']
        path = (Path(public) / name).resolve()
        assert path.parent == Path(public).resolve() and path.is_file()
        media = mimetypes.guess_type(name)[0]
        assert media in {'image/png', 'image/jpeg', 'image/webp'}
        images.append(dict(type='image_url', image_url=dict(url='data:' + media + ';base64,' +
                      base64.b64encode(path.read_bytes()).decode())))
    assert images
    return images


def request_body(body, used, images):
    result = copy.deepcopy(body)
    assert result['model'] == MODEL and result.get('stream') is True
    thinking = result.get('thinking', {})
    assert thinking.get('type') == 'enabled' and thinking.get('effort') == 'high'
    assert result.get('reasoning_effort', 'high') == 'high'
    assert all(tool['function']['name'] in TOOLS for tool in result.get('tools', []))
    result.pop('max_completion_tokens', None)
    result.update(max_tokens=128000, reasoning_effort='high', stream_options={'include_usage': True})
    current = used + 1
    notice = (f'[DIRECT_HARNESS_BUDGET] CURRENT NORMAL ROUND {current}/5. '
              f'AFTER THIS RESPONSE: {5-current} normal model rounds remain. '
              'All native tool interactions and final code share five normal replies across sessions. '
              'Errors have at most three additional retries and never reset normal replies. ')
    if current >= 3:
        notice += 'Finalize your complete reconstruction now; avoid optional exploration. '
    if current == 5:
        notice += 'FINAL SUBMISSION DEADLINE: return the complete executable Python source NOW. Tools are disabled. '
        result['tool_choice'] = 'none'
    result['messages'].insert(0, dict(role='system', content=notice))
    first = next(message for message in result['messages'] if message['role'] == 'user')
    content = first['content']
    if isinstance(content, str):
        content = [dict(type='text', text=content)]
    if not any(part.get('type') == 'image_url' for part in content):
        first['content'] = content + copy.deepcopy(images)
    return result


def parse_stream(path):
    models, reasons, text, usage = set(), [], [], {}
    done = False
    tool_calls = False
    for line in Path(path).read_text().splitlines():
        if not line.startswith('data:'):
            continue
        value = line[5:].strip()
        if not value:
            continue
        if done:
            raise ValueError('Events after terminal marker')
        if value == '[DONE]':
            done = True
            continue
        event = json.loads(value)
        if event.get('error'):
            raise ValueError('Upstream stream error')
        if event.get('model'):
            models.add(event['model'])
        if isinstance(event.get('usage'), dict):
            usage.update(event['usage'])
        for choice in event.get('choices', []):
            assert choice.get('index', 0) == 0
            delta = choice.get('delta', {})
            text.append(delta.get('content') or '')
            tool_calls = tool_calls or bool(delta.get('tool_calls'))
            if choice.get('finish_reason'):
                reasons.append(choice['finish_reason'])
    return dict(terminal=done and len(reasons) == 1 and reasons[0] in {'stop', 'tool_calls'},
                identity_verified=models == {MODEL}, returned_models=sorted(models),
                stop_reasons=reasons, text=''.join(text), tool_calls=tool_calls, usage=usage or None)


class Relay(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = False

    def __init__(self, socket, folder, directory, images, base, key):
        self.folder, self.directory = Path(folder), Path(directory)
        self.images, self.base, self.key = images, base.rstrip('/'), key
        self.sequence = 0
        self.sequence_lock = threading.Lock()
        self.fatal = None
        super().__init__(str(socket), Handler)

    def __enter__(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *arguments):
        self.shutdown()
        self.server_close()
        self.thread.join()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *arguments):
        pass

    def reply(self, status, data, content_type='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_GET(self):
        self.reply(403, b'{"error":{"message":"Only model inference is allowed"}}')

    def do_POST(self):
        import frozen_budget as budget
        relay = self.server
        if self.path != '/v1/chat/completions':
            self.reply(403, b'{"error":{"message":"Endpoint is not allowed"}}')
            return
        with relay.sequence_lock:
            index = relay.sequence
            relay.sequence += 1
        wire = relay.folder / 'wire' / f'{index:04d}'
        ledger_key = str(wire.relative_to(relay.directory))
        allowed, used, reason = budget.reserve(relay.directory, ledger_key)
        if not allowed:
            budget.mark_limit(relay.directory, reason)
            self.reply(429, b'{"error":{"message":"Persistent task budget exhausted"}}')
            return
        receipt = dict(http_status=None, terminal=False, identity_verified=False)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            assert 0 < length <= 16 * 1024**2
            body = json.loads(self.rfile.read(length))
            body = request_body(body, used, relay.images)
            wire.mkdir(parents=True)
            save(wire / 'request.json', dict(path=self.path, body=body))
            save(wire / 'started.json', dict(unix=time.time(), normal_round=used+1))
            headers = {'Authorization': 'Bearer ' + relay.key, 'Content-Type': 'application/json'}
            request = urllib.request.Request(relay.base + '/chat/completions',
                       data=json.dumps(body).encode(), headers=headers, method='POST')
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                response = opener.open(request, timeout=900)
            except urllib.error.HTTPError as error:
                receipt['http_status'] = error.code
                raw = error.read()
                (wire / 'response.error').write_bytes(raw)
                save(wire / 'receipt.json', receipt)
                if error.code in {401, 402, 403}:
                    relay.fatal = 'authentication_or_quota'
                budget.settle(relay.directory, ledger_key)
                self.reply(error.code, raw)
                return
            with response, (wire / 'response.sse').open('wb') as output:
                receipt['http_status'] = response.status
                started = time.monotonic()
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                terminal_line = b''
                while True:
                    if time.monotonic() - started > 900:
                        raise TimeoutError('Upstream wall limit')
                    line = response.readline(4 * 1024**2)
                    if not line:
                        break
                    output.write(line)
                    output.flush()
                    if line.strip() == b'data: [DONE]':
                        terminal_line = line
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                parsed = parse_stream(wire / 'response.sse')
                receipt.update({name: value for name, value in parsed.items() if name != 'text'})
                receipt.update(reasoning_effort='high', thinking=body['thinking'], max_tokens=128000,
                               request_sha256=hashlib.sha256((wire/'request.json').read_bytes()).hexdigest())
                if parsed['returned_models'] and not parsed['identity_verified']:
                    relay.fatal = 'model_identity'
                save(wire / 'receipt.json', receipt)
                budget.settle(relay.directory, ledger_key)
                if terminal_line:
                    self.wfile.write(terminal_line + b'\n')
                    self.wfile.flush()
                self.close_connection = True
        except Exception as error:
            if wire.exists():
                receipt.update(error_type=type(error).__name__)
                save(wire / 'receipt.json', receipt)
            else:
                relay.fatal = 'request_configuration'
            self.close_connection = True
        finally:
            budget.settle(relay.directory, ledger_key)


def cli_config():
    return '''default_model = "benchmark"
auto_session_title = false
default_permission_mode = "auto"
telemetry = false
disable_feedback_survey = true
merge_all_available_skills = false
[thinking]
enabled = true
effort = "high"
[providers.benchmark]
type = "kimi"
base_url = "http://127.0.0.1:18080/v1"
api_key = "benchmark-relay-placeholder"
[models.benchmark]
provider = "benchmark"
model = "kimi-k3.1-pro"
max_context_size = 262144
max_output_size = 128000
capabilities = ["thinking", "image_in", "tool_use"]
support_efforts = ["high"]
default_effort = "high"
[loop_control]
max_steps_per_turn = 12
max_attempts_per_step = 1
compaction_max_attempts = 1
[model_catalog]
refresh_on_start = false
refresh_interval_ms = 0
[background]
keep_alive_on_exit = false
bash_auto_background_on_timeout = false
print_background_mode = "exit"
'''


def cli_session(runtime, directory, folder, public, base, key, feedback=''):
    source, work = folder/'input', folder/'work'
    source.mkdir()
    work.mkdir()
    for path in Path(public).iterdir():
        assert path.is_file() and not path.is_symlink()
        shutil.copyfile(path, source/path.name)
    (source/'empty-skills').mkdir()
    (work/'.kimi-code').mkdir()
    (work/'.kimi-code/config.toml').write_text(cli_config())
    profile = ('---\nname: benchmark-actor\ndescription: Reconstruct public RGB using native tools\n'
               'tools: [Bash, Read, Write, Edit, Glob, Grep]\nsubagents: []\n---\n'
               'You are Kimi Code CLI, a coding agent. Use your native tools in the isolated workspace.\n' + PROMPT)
    (source/'actor.md').write_text(profile)
    (source/'bootstrap.mjs').write_text(
        "process.env.KIMI_CODE_HOME='/work/.kimi-code';\n"
        "await import('/agent/dsh/node_modules/@moonshot-ai/kimi-code/dist/main.mjs');\n")
    prompt = PROMPT + ('\nPrevious final-format error: ' + feedback if feedback else '')
    (folder/'prompt.txt').write_text(prompt)
    argv = ['/agent/cli', '/input/bootstrap.mjs', '--model', 'benchmark',
            '--agent-file', '/input/actor.md', '--skills-dir', '/input/empty-skills',
            '--output-format', 'stream-json', '--prompt', prompt]
    deployment = Path(runtime['namespace']).parent
    with tempfile.TemporaryDirectory(prefix='kimi-official-harness-') as temporary:
        temp = Path(temporary)
        (temp/'root').mkdir()
        socket = temp/'relay.sock'
        spec = dict(binary=runtime['node'], package=runtime['harness_package'], argv=argv,
                    helpers={'node': runtime['node']}, framework_src=str(deployment.parents[2]),
                    input=str(source.resolve()), work=str(work.resolve()), relay=str(socket), memory_gib=8,
                    blender_reference=runtime['blender_reference'],
                    python_tool_environment=dict(host_packages=runtime['python_tools'],
                        host_guide=runtime['tools_guide'], rg=runtime['rg']),
                    receipt_path=str((folder/'namespace_resources.json').resolve()))
        spec_path = temp/'spec.json'
        spec_path.write_text(json.dumps(spec))
        save(folder/'namespace_spec.json', spec)
        with Relay(socket, folder, directory, public_images(public), base, key) as relay:
            command = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--pid', '--fork',
                       '--kill-child=SIGKILL', '--net', '--ipc', '--uts', sys.executable,
                       runtime['namespace'], str(temp/'root'), str(spec_path)]
            with (folder/'events.jsonl').open('wb') as output, (folder/'stderr.log').open('wb') as errors:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                                         env=dict(os.environ), start_new_session=True, close_fds=True)
                try:
                    child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    save(folder/'process.json', dict(returncode=child.returncode, timed_out=True))
                    return 'session_timeout'
            save(folder/'process.json', dict(returncode=child.returncode, fatal=relay.fatal))
            return relay.fatal


def cached_final(directory):
    attempts = sorted(Path(directory).glob('agent_attempts/*'))
    if not attempts:
        return None
    folder = attempts[-1]
    wires = sorted((folder/'wire').glob('[0-9]*'))
    if not wires:
        return None
    for wire in wires:
        receipt = read(wire/'receipt.json', {})
        if receipt.get('returned_models') and receipt['returned_models'] != [MODEL]:
            return None
    last = wires[-1]
    receipt = read(last/'receipt.json', {})
    if not (receipt.get('http_status') == 200 and receipt.get('terminal')
            and receipt.get('identity_verified') and not (last/'format_rejected.json').exists()):
        return None
    parsed = parse_stream(last/'response.sse')
    if not (parsed['terminal'] and parsed['identity_verified']):
        return None
    if parsed['stop_reasons'] != ['stop'] or parsed['tool_calls']:
        return None
    text = parsed['text']
    events_path = folder/'events.jsonl'
    if not events_path.exists():
        raise SubmissionFormatError('Official CLI did not publish a final message')
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip().startswith('{')]
    assistants = [event for event in events if event.get('role') == 'assistant']
    if not assistants or assistants[-1].get('content') != text or assistants[-1].get('tool_calls'):
        raise SubmissionFormatError('Official CLI final does not match the verified upstream final')
    code = extract_code(text)
    if not re.search(r'(?m)^\s*(?:import bpy\b|from bpy\b)', code):
        raise SubmissionFormatError('Final answer contains no standalone Blender program')
    if not 0 < len(code.encode()) <= 200000:
        raise SubmissionFormatError('Final source exceeds limit')
    return dict(code=code, used_skills=[], summary='', wire=str(last.relative_to(directory)),
                raw_sha256=hashlib.sha256(text.encode()).hexdigest())


class Adapter:
    def __init__(self, runtime, base, key):
        self.runtime, self.base, self.key = runtime, base, key
        self.stop_requested = False

    def call(self, directory, public):
        import frozen_budget as budget
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        budget.inspect_budget(directory, recover=True)
        feedback = ''
        while True:
            try:
                answer = cached_final(directory)
            except SubmissionFormatError as error:
                folder = sorted((directory/'agent_attempts').iterdir())[-1]
                budget.reject_final(directory, folder)
                feedback = str(error)
                answer = None
            if answer is not None:
                old = read(directory/'answer.json')
                assert old is None or old == answer
                save(directory/'answer.json', answer)
                return answer
            normal, failed, _ = budget.inspect_budget(directory)
            if normal >= 5 or failed >= 4:
                return None
            if self.stop_requested:
                raise InterruptedError('Checkpoint requested')
            attempts = directory/'agent_attempts'
            attempts.mkdir(exist_ok=True)
            count = len(list(attempts.iterdir()))
            if count >= 4:
                return None
            folder = attempts/f'{count+1:02d}'
            folder.mkdir()
            fatal = cli_session(self.runtime, directory, folder, public, self.base, self.key, feedback)
            if fatal in {'authentication_or_quota', 'model_identity', 'request_configuration'}:
                self.stop_requested = True
                raise RuntimeError(fatal)
            if not list((folder/'wire').glob('*/started.json')):
                raise RuntimeError('Official CLI exited before any inference request')
