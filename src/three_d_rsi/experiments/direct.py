"""One raw model response, no tools, feedback, memory or automatic rebilling."""
import ast
import base64
import hashlib
import json
import mimetypes
from pathlib import Path
import re

from three_d_rsi.rsi.campaign import frozen
from three_d_rsi.rsi.store import atomic, digest, read
from .settings import credentials

SYSTEM = '''Reconstruct the supplied calibrated RGB task. Return one complete Python code block with no extra prose. Use Blender 5.0 Python (bpy). Supply complete, syntactically valid Python code.

Build a standalone scene at frame 1, in meters (unit scale_length=1). Preserve the complete object or scene across all supplied views, including metric dimensions, orientation, geometric detail, materials and relative placement. Leave visible, finite, nonempty mesh geometry; convert procedural geometry to mesh or realize its instances. Use built-in/procedural materials with no external assets or add-ons. Keep distinct physical objects separately positioned; do not add a background plane absent from the reference.

The submitted Blender script must not render, modify render settings or compositing, create cameras/lights, access the network, read host files, or exit Blender. The evaluator saves prediction.blend and controls all cameras, lighting and rendering. Available modeling modules include the Python standard library, bpy, mathutils and NumPy. The runtime is headless Blender/bpy 5.0.1 with CPython 3.11.5 and NumPy 1.26.4.

The execution budget is 1800 cumulative CPU seconds and 1800 wall seconds with 32 GiB memory. Evaluated geometry must stay below 20 million triangles. The single-file limit, including prediction.blend, is 128 MiB; /work has 256 MiB and 1024 inodes, /tmp has 512 MiB and 4096 inodes. Execution limits are 256 open files, 64 processes and 512 threads. These execution limits override historical resource limits printed in the task instruction.

Return the complete script in the final answer. There is one scored submission per task, no execution or score feedback, no external tools and no cross-task memory. One global XYZ translation is ignored by scoring; rotation, scale and per-object alignment are not fitted.'''


def content(public):
    public = Path(public)
    cameras = read(public / 'cameras.json')
    parts = [dict(type='text', text=(public / 'instruction.txt').read_text()),
             dict(type='text', text=(public / 'cameras.json').read_text())]
    for camera in cameras['cameras']:
        path = (public / camera['image']).resolve()
        if path.parent != public.resolve() or not path.is_file():
            raise ValueError('Invalid public image path')
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in {'image/png', 'image/jpeg', 'image/webp'}:
            raise ValueError('Unsupported image type')
        parts.append(dict(type='image_url', image_url=dict(detail='high',
            url='data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode())))
    return parts


class DirectAdapter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = cfg['model']
        self.harness_identity = dict(mode='direct', tools=False, memory=False,
            api_format=cfg.get('api_format', 'chat-completions'), system_sha256=digest(SYSTEM),
            reasoning_effort=cfg['reasoning_effort'], max_tokens=cfg.get('max_output_tokens', 128000))

    def call(self, directory, public):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        parts = content(public)
        request = dict(model=self.model, messages=[dict(role='system', content=SYSTEM),
            dict(role='user', content=parts)], max_tokens=self.cfg.get('max_output_tokens', 128000),
            reasoning_effort=self.cfg['reasoning_effort'], stream=True, stream_options={'include_usage': True})
        # Vendor options are frozen with the run, e.g. thinking={type:enabled}.
        options = self.cfg.get('request_options', {})
        if {'model', 'messages', 'input', 'tools', 'instructions', 'stream'} & options.keys():
            raise ValueError('request_options cannot replace model inputs or enable tools')
        request.update(options)
        frozen(directory / 'identity.json', dict(request=digest(request), harness=self.harness_identity))
        raw = directory / 'response.json'
        if raw.exists():
            result = read(raw)
        else:
            marker = directory / 'started.json'
            if marker.exists():
                raise RuntimeError('Unresolved paid request retained; automatic reissue is disabled')
            base, key = credentials(self.cfg)
            frozen(directory / 'route.json', dict(base_url_sha256=digest(base), trust_env=False))
            atomic(marker, dict(request_sha256=digest(request), automatic_retries=0))
            try:
                result = self.request(base, key, request, directory)
            except Exception as exc:
                atomic(directory / 'error.json', dict(type=type(exc).__name__, usage_unknown=True))
                raise
            atomic(raw, result)
        if result.get('models') != [self.model] or result.get('finish_reason') != 'stop':
            return None
        text = result['text']
        blocks = list(re.finditer(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', text, re.S | re.I))
        if len(blocks) != 1 or text[:blocks[0].start()].strip() or text[blocks[0].end():].strip():
            return None
        code = blocks[0].group(1)
        try:
            if not code.strip() or len(code) > 200000:
                return None
            ast.parse(code)
        except SyntaxError:
            return None
        return dict(code=code, used_skills=[], summary='')

    def request(self, base, key, request, directory):
        import httpx
        timeout = self.cfg.get('api_timeout_seconds', 900)
        fmt = self.cfg.get('api_format', 'chat-completions')
        if fmt == 'responses':
            from openai import OpenAI
            from three_d_rsi.rsi.responses_stream import consume
            parts = [dict(type='input_text', text=p['text']) if p['type'] == 'text' else
                     dict(type='input_image', image_url=p['image_url']['url'], detail='high')
                     for p in request['messages'][1]['content']]
            payload = dict(model=self.model, instructions=SYSTEM,
                input=[dict(role='user', content=parts)], reasoning={'effort': self.cfg['reasoning_effort']},
                max_output_tokens=request['max_tokens'], stream=True, store=False)
            payload.update(self.cfg.get('request_options', {}))
            with OpenAI(base_url=base, api_key=key, max_retries=0, timeout=timeout,
                        http_client=httpx.Client(trust_env=False, timeout=timeout)) as client:
                with (directory / 'stream.jsonl').open('x') as log:
                    row = consume(client, payload, log, lambda usage: None)
            return dict(text=row['text'], finish_reason=row['finish_reason'],
                        models=row['returned_models'], usage=row['usage'])
        if fmt not in {'chat-completions', 'anthropic', 'gemini'}:
            raise ValueError('Unsupported direct API format')
        endpoint, headers, payload = '/chat/completions', {'Authorization': 'Bearer ' + key}, request
        if fmt == 'anthropic':
            parts = []
            for part in request['messages'][1]['content']:
                if part['type'] == 'text':
                    parts.append(part)
                else:
                    info, data = part['image_url']['url'].split(',', 1)
                    parts.append(dict(type='image', source=dict(type='base64', media_type=info[5:-7], data=data)))
            endpoint, headers = '/messages', {'x-api-key': key, 'anthropic-version': '2023-06-01'}
            payload = dict(model=self.model, system=SYSTEM, messages=[dict(role='user', content=parts)],
                max_tokens=request['max_tokens'], stream=True, thinking={'type': 'adaptive'},
                output_config={'effort': self.cfg['reasoning_effort']})
            payload.update(self.cfg.get('request_options', {}))
        elif fmt == 'gemini':
            from urllib.parse import quote
            endpoint = '/models/' + quote(self.model, safe='') + ':streamGenerateContent?alt=sse'
            headers = {'x-goog-api-key': key}
            parts = []
            for part in request['messages'][1]['content']:
                if part['type'] == 'text':
                    parts.append({'text': part['text']})
                else:
                    info, data = part['image_url']['url'].split(',', 1)
                    parts.append(dict(inlineData=dict(mimeType=info[5:-7], data=data)))
            payload = dict(systemInstruction={'parts': [{'text': SYSTEM}]}, contents=[{'role':'user','parts':parts}],
                generationConfig=dict(maxOutputTokens=request['max_tokens'],
                    thinkingConfig={'thinkingLevel': self.cfg['reasoning_effort'].upper()}))
            payload.update(self.cfg.get('request_options', {}))
        models, text, usage, finish = set(), [], {}, None
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            with client.stream('POST', base + endpoint, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    raise RuntimeError('Direct API HTTP status ' + str(response.status_code))
                with (directory / 'stream.jsonl').open('x') as log:
                    for line in response.iter_lines():
                        if not line.startswith('data:') or line[5:].strip() in {'', '[DONE]'}:
                            continue
                        item = json.loads(line[5:])
                        log.write(json.dumps(item, ensure_ascii=False) + '\n'); log.flush()
                        if item.get('error') or item.get('type') == 'error':
                            raise RuntimeError('Provider stream error; evidence retained')
                        if fmt == 'chat-completions':
                            if item.get('model'): models.add(item['model'])
                            if item.get('usage'): usage.update(item['usage'])
                            for c in item.get('choices', []):
                                if c.get('index', 0) == 0:
                                    text.append(c.get('delta', {}).get('content') or '')
                                    finish = c.get('finish_reason') or finish
                        elif fmt == 'anthropic':
                            msg = item.get('message', {})
                            if msg.get('model'): models.add(msg['model'])
                            usage.update(msg.get('usage', {})); usage.update(item.get('usage', {}))
                            delta = item.get('delta', {})
                            if delta.get('type') == 'text_delta': text.append(delta['text'])
                            if delta.get('stop_reason') == 'end_turn': finish = 'stop'
                            if delta.get('stop_reason') and delta['stop_reason'] != 'end_turn': finish = delta['stop_reason']
                        else:
                            if item.get('modelVersion'): models.add(item['modelVersion'])
                            usage.update(item.get('usageMetadata', {}))
                            for c in item.get('candidates', []):
                                if c.get('index', 0) == 0:
                                    text.extend(p.get('text', '') for p in c.get('content', {}).get('parts', []) if not p.get('thought'))
                                    if c.get('finishReason'): finish = 'stop' if c['finishReason'] == 'STOP' else c['finishReason']
        return dict(text=''.join(text), finish_reason=finish, models=sorted(models), usage=usage or None)
