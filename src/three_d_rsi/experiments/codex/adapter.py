import contextvars
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

import boot
import memory
import native as legacy
from three_d_rsi.agent.runtime_config import bootstrap_env
from three_d_rsi.rsi.agent_contract import parse_object
from three_d_rsi.rsi.agent_relay import Relay
from three_d_rsi.rsi.campaign import PauseRequested, frozen
from three_d_rsi.rsi.official_agent import OfficialAgentAdapter, AgentAttemptsExhausted, cli_arguments
from three_d_rsi.rsi.reliability import ResponseFormatError, validate_response
from three_d_rsi.rsi.runtime import materialize_context
from three_d_rsi.rsi.store import atomic, digest, read, write_new
from ..response_code import extract_code

from .budget import bounded_relay, inspect_budget, reject_final
from .paths import MODEL, REVISION, SOURCE, sha

ROLE = contextvars.ContextVar('codex_rsi_role', default=None)
TEST_LIBRARY = contextvars.ContextVar('codex_test_library', default=None)
TRAIN_LIMITS = dict(normal=1, failed=6)
TEST_LIMITS = dict(normal=8, failed=3)
EVOLVER_LIMITS = dict(normal=24, failed=6)


def batch_validate(payload, answer, bundle, callback=None):
    token = legacy.VIEW.set((bundle, callback))
    try:
        legacy.validate('manage', payload, answer)
    finally:
        legacy.VIEW.reset(token)


def full_context(bundle):
    from frozen_integrated import full_context as original
    return original(bundle)


def final_text(folder):
    terminal = []
    for line in (folder / 'events.jsonl').read_text(errors='replace').splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') in {'turn.completed', 'turn.failed'}:
            terminal.append(event['type'])
    if not terminal or terminal[-1] != 'turn.completed':
        raise ValueError('Incomplete official Codex turn')
    path = folder / 'work/result.txt'
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 4 * 1024**2:
        raise ValueError('Invalid native final-answer file')
    return path.read_text().strip()


class CodexAdapter(OfficialAgentAdapter):
    def __init__(self, base_url, api_key, runtime, environment, environment_identity):
        super().__init__(engine='codex', binary=environment['binaries']['gpt'], base_url=base_url,
                         api_key=api_key, model=MODEL, reasoning_effort='high', max_tokens=128000,
                         max_requests=30, timeout=3600, proxy=None, rsi=True)
        self.runtime = runtime
        self.harness_identity.update(protocol=REVISION, environment=environment_identity,
            training_actor=dict(code_only=True, normal_requests=1, session_attempts=6),
            evolver=dict(normal_requests_per_session=24, output_tokens=32768, session_seconds=1200,
                         session_attempts=6, context_window=196608, auto_compact_token_limit=108134),
            testing_actor=dict(normal_requests=8, error_retries=2, failed_attempts=3,
                               session_attempts=3, last_request_tools_enabled=True),
            library_updates='Library, Tree and Graph; training only', direct=True)

    def batch_call(self, payload, directory, bundle, source, callback=None):
        directory = Path(directory)
        frozen(directory / 'payload.json', payload)
        token = ROLE.set((bundle, Path(source), callback))
        try:
            return self.call('manage', payload, directory)
        finally:
            ROLE.reset(token)

    def call(self, role, payload, directory, public=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        test = TEST_LIBRARY.get() is not None
        evolver = payload.get('stage') in {'retrieve', 'review'}
        maximum = 3 if test else 6
        limits = EVOLVER_LIMITS if evolver else TEST_LIMITS if test else TRAIN_LIMITS
        identity = dict(role=role, payload=payload, harness=self.harness_identity,
                        public={path.name: sha(path) for path in sorted(Path(public).iterdir()) if path.is_file()} if public else None,
                        visible_bundle=digest(TEST_LIBRARY.get()) if test else None)
        frozen(directory / 'agent_identity.json', identity)
        if (directory / 'response.json').exists():
            return read(directory / 'response.json')
        if not evolver:
            normal, failed = inspect_budget(directory, limits, recover=True)
            if normal >= limits['normal'] or failed >= limits['failed']:
                raise AgentAttemptsExhausted('Persistent Actor request budget exhausted')
        for attempt in range(maximum):
            folder = directory / 'agent_attempts' / f'{attempt:02d}'
            if (folder / 'error.json').exists():
                continue
            if (folder / 'started.json').exists() and not (folder / 'final.json').exists():
                write_new(folder / 'error.json', dict(type='InterruptedAgentSession', usage_unknown=True))
                continue
            if (folder / 'final.json').exists():
                answer = read(folder / 'final.json')
            else:
                if self.stop_requested:
                    raise PauseRequested('Checkpoint before native Codex session')
                if not evolver:
                    normal, failed = inspect_budget(directory, limits)
                    if normal >= limits['normal'] or failed >= limits['failed']:
                        break
                upstream = directory / 'upstream_failure_budget.json'
                if upstream.exists() and read(upstream)['used'] >= limits['failed']:
                    break
                folder.mkdir(parents=True, exist_ok=True)
                write_new(folder / 'started.json', dict(unix=time.time(), identity=digest(identity)))
                atomic(directory / 'agent_session_budget.json', dict(used=attempt + 1, maximum=maximum))
                try:
                    text = self.session(payload, folder, public, evolver, test, limits)
                    if evolver:
                        answer = parse_object(text)
                        bundle, _, callback = ROLE.get()
                        batch_validate(payload, answer, bundle, callback)
                    else:
                        code = extract_code(text)
                        answer = dict(code=code, used_skills=[], summary='')
                        validate_response('actor', payload, answer)
                        write_new(folder / 'submission_parse.json', dict(raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                            code_sha256=hashlib.sha256(code.encode()).hexdigest(), code_logic_rewritten=False))
                    write_new(folder / 'final.json', answer)
                except Exception as exc:
                    if isinstance(exc, (ValueError, FileNotFoundError, ResponseFormatError)):
                        reject_final(folder if evolver else directory, limits, folder)
                    row = dict(type=type(exc).__name__, unix=time.time(), raw_evidence_retained=True)
                    if isinstance(exc, ResponseFormatError):
                        row['contract_error'] = str(exc)[:1000]
                    write_new(folder / 'error.json', row)
                    continue
            write_new(directory / 'response.json', answer)
            self._cost(directory)
            return answer
        self._cost(directory)
        raise AgentAttemptsExhausted('Native Codex persistent session/request budget exhausted')

    def session(self, payload, folder, public, evolver, test, limits):
        source, work = folder / 'input', folder / 'work'
        source.mkdir()
        work.mkdir()
        images = []
        if public:
            for path in Path(public).iterdir():
                if path.is_file():
                    shutil.copyfile(path, source / path.name)
            cameras = read(source / 'cameras.json')
            images = ['/input/' + row['image'] for row in cameras['cameras']]
        if evolver:
            bundle, evidence, _ = ROLE.get()
            memory.export(bundle, source / 'library')
            shutil.copytree(evidence, source / 'evidence')
            system = legacy.SELECT if payload['stage'] == 'retrieve' else legacy.REVIEW.replace(
                'Choose zero, one or two tasks worth\nretrying; after the first review choose only among retry_targets, with attempts<3.',
                'Choose zero to five tasks from this batch worth retrying, each with attempts<3. Each review may choose any eligible task in this batch.')
            system += ('\nUse the official Codex native tool loop. Read /input/payload.json. '
                       'Python image/geometry tools and /reference/agent-tools/README.md are installed. '
                       'Blender API manual: /reference/blender-python. Do not install packages. '
                       'Use at most 24 model requests and 1200 seconds; finish with the decision JSON.\n')
            tokens, timeout = 32768, 1200
        else:
            system = ('Reconstruct the supplied calibrated RGB views using Blender 5.0.1 Python. '
                      'Return only complete executable Blender Python source in the final response. '
                      'The harness executes and scores your code independently. Never install packages, '
                      'run Blender, render previews or access evaluation feedback. '
                      'Use /input/skills on sys.path when importing supplied skill helpers. ')
            if test:
                bundle = TEST_LIBRARY.get()
                memory.export(bundle, source / 'library')
                materialize_context(source, full_context(bundle))
                system += ('You have at most 8 normal model requests including retrieval, all tool interactions '
                           'and final code, shared across sessions/restarts, plus at most 2 error retries. '
                           'There is no separate Evolver. Select relevant skills from /input/library/catalog-*.json, '
                           'Tree parent pointers and Graph associations in /input/library/graph.json. '
                           'Batch-read useful complete nodes and code dependencies. Associations are not prerequisites. '
                           'Enabled memory is frozen and read-only. Tools remain enabled on request 8, '
                           'but no request 9 is available. Finish all tools before returning final code. ')
            else:
                system += ('This is a code-only Actor: no tools or exploratory analysis. '
                           'Images, cameras, selected skills and previous feedback are supplied directly. '
                           'Generate the entire solution in one response. ')
                materialize_context(source, payload['skill_context'])
            tokens, timeout = 128000, 3600
        supplied = dict(payload)
        if public:
            supplied['cameras'] = read(source / 'cameras.json')
        frozen(source / 'payload.json', supplied)
        prompt = system + '\n\n' + json.dumps(supplied, ensure_ascii=False)
        rejections = [read(path).get('contract_error') for path in sorted(folder.parent.glob('*/error.json'))]
        if any(rejections):
            prompt += '\nPrevious response contract errors: ' + json.dumps([row for row in rejections if row])
        config = [f'model = {json.dumps(self.model)}', 'model_provider = "benchmark"',
                  'model_reasoning_effort = "high"', 'approval_policy = "never"',
                  'sandbox_mode = "danger-full-access"', 'web_search = "disabled"']
        if evolver:
            config += ['model_context_window = 196608', 'model_auto_compact_token_limit = 108134']
        config += ['[model_providers.benchmark]', 'name = "Benchmark gateway"',
                   'base_url = "http://127.0.0.1:18080/v1"', 'env_key = "OPENAI_API_KEY"',
                   'wire_api = "responses"', 'request_max_retries = 0', 'stream_max_retries = 0',
                   'supports_websockets = false', '']
        (source / 'config.toml').write_text('\n'.join(config))
        argv = cli_arguments('codex', self.model, 'high', images)
        directory = folder if evolver else folder.parent.parent
        relay_type = bounded_relay(legacy.joined(Relay), directory, limits,
                                   code_only=not evolver and not test, max_tokens=tokens)
        with tempfile.TemporaryDirectory(prefix='codex-rsi-') as temporary:
            temporary = Path(temporary)
            root = temporary / 'root'
            root.mkdir()
            socket = temporary / 'relay.sock'
            spec = dict(engine='codex', binary=self.binary,
                helpers={name: path for name, path in self.helpers.items() if name != 'rg'}, companion=None,
                framework_src=str(SOURCE), blender_reference=self.runtime['blender_reference'],
                python_tool_environment=dict(host_packages=self.runtime['python_tools'],
                    host_guide=self.runtime['tools_guide'], rg=self.runtime['rg']),
                input=str(source.resolve()), work=str(work.resolve()), relay=str(socket), argv=argv,
                memory_gib=8, max_tokens=tokens,
                receipt_path=str((folder / 'namespace_resources.json').resolve()))
            spec_path = temporary / 'spec.json'
            spec_path.write_text(json.dumps(spec))
            write_new(folder / 'namespace_spec.json', spec)
            write_new(folder / 'invocation.json', dict(argv=argv, model=MODEL, effort='high', max_tokens=tokens,
                limits=limits, evolver=evolver, test=test, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
            namespace = Path(__file__).with_name('namespace.py')
            command = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--pid', '--fork',
                       '--kill-child=SIGKILL', '--net', '--ipc', '--uts', sys.executable,
                       str(namespace), str(root), str(spec_path)]
            with relay_type(socket, folder / 'wire', base_url=self.base_url, api_key=self._api_key,
                model=MODEL, engine='codex', proxy=None, max_tokens=tokens, max_requests=30,
                timeout=900, failure_budget=folder.parent.parent / 'upstream_failure_budget.json',
                failure_limit=limits['failed']) as relay:
                with (folder / 'events.jsonl').open('wb') as stdout, (folder / 'stderr.log').open('wb') as stderr:
                    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                             env=bootstrap_env(), start_new_session=True, close_fds=True)
                    try:
                        child.communicate(prompt.encode(), timeout=timeout)
                    except BaseException:
                        if child.poll() is None:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                        raise
                receipts = relay.receipts()
            write_new(folder / 'process.json', dict(returncode=child.returncode))
            if any(row.get('returned_models') and row['returned_models'] != [MODEL] for row in receipts):
                raise ValueError('Unexpected upstream model')
            if child.returncode or not receipts or not all(receipts[-1].get(key) for key in ('terminal', 'identity_verified')):
                raise RuntimeError('Native Codex session incomplete; evidence retained')
            return final_text(folder)
