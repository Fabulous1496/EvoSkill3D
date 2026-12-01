"""Recover only a complete identity-verified native end_turn from saved SSE.

This never generates, reads tool code as a final, or repairs program logic.
"""
import ast
import hashlib
import json
from pathlib import Path

MODEL = 'deepseek-v4.1-flash-1017'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stream_text(folder):
    receipt = json.loads((folder / 'receipt.json').read_text())
    if not (receipt.get('http_status') == 200 and receipt.get('terminal') is True
            and receipt.get('identity_verified') is True and receipt.get('returned_models') == [MODEL]
            and receipt.get('stop_reasons') == ['end_turn']):
        raise ValueError('Not a verified complete native final')
    blocks, closed, stopped, reason, models = {}, set(), False, None, []
    for line in (folder / 'response.sse').read_text().splitlines():
        if not line.startswith('data:'):
            continue
        event = json.loads(line[5:].strip())
        kind = event.get('type')
        if stopped:
            raise ValueError('Events after terminal stop')
        if kind == 'message_start':
            models.append(event['message']['model'])
        elif kind == 'content_block_start':
            index, block = event['index'], event['content_block']
            if index in blocks:
                raise ValueError('Duplicate stream block')
            blocks[index] = dict(type=block['type'], text=block.get('text', ''))
        elif kind == 'content_block_delta':
            index, delta = event['index'], event['delta']
            if index in closed or index not in blocks:
                raise ValueError('Invalid stream delta')
            if delta.get('type') == 'text_delta':
                if blocks[index]['type'] != 'text':
                    raise ValueError('Mismatched text delta')
                blocks[index]['text'] += delta['text']
        elif kind == 'content_block_stop':
            closed.add(event['index'])
        elif kind == 'message_delta':
            reason = (event.get('delta') or {}).get('stop_reason') or reason
        elif kind == 'message_stop':
            stopped = True
        elif kind == 'error':
            raise ValueError('Error stream')
    if not (models == [MODEL] and stopped and reason == 'end_turn' and set(blocks) == closed):
        raise ValueError('Incomplete or wrong-identity stream')
    if any(block['type'] not in ('text', 'thinking', 'redacted_thinking') for block in blocks.values()):
        raise ValueError('Tool calls are not final code')
    return ''.join(blocks[i]['text'] for i in sorted(blocks) if blocks[i]['type'] == 'text')


def recover_final(folder):
    """Return None on uncertainty; require CLI final to match upstream bytes."""
    from response_code import extract_code
    folder = Path(folder)
    try:
        wires = sorted(p for p in (folder / 'wire').iterdir() if p.is_dir() and p.name.isdigit())
        if not wires:
            return None
        # A later wire request, including an incomplete request, disqualifies
        # an earlier final. A locally blocked sixth request creates no wire.
        last = wires[-1]
        for wire in wires:
            receipt = wire / 'receipt.json'
            if receipt.exists():
                models = json.loads(receipt.read_text()).get('returned_models', [])
                if models and models != [MODEL]:
                    return None
        text = stream_text(last)
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines() if line.strip()]
        finals = [e for e in events if e.get('type') == 'final']
        if len(finals) != 1 or finals[0].get('text') != text:
            return None
        code = extract_code(text)
        tree = ast.parse(code)
        if not any((isinstance(n, ast.Import) and any(a.name == 'bpy' for a in n.names))
                   or (isinstance(n, ast.ImportFrom) and n.module == 'bpy') for n in ast.walk(tree)):
            return None
        evidence = {str(p.relative_to(folder)): sha(p) for p in
                    (last/'receipt.json', last/'response.sse', folder/'events.jsonl')}
        audit = dict(schema='rsi-verified-terminal-1', evidence=evidence,
                     raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     code_sha256=hashlib.sha256(code.encode()).hexdigest(), new_model_calls=0,
                     cli_reason=finals[0].get('reason'), code_logic_rewritten=False)
        return dict(answer=dict(code=code, used_skills=[], summary=''), audit=audit)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError):
        return None


def accept_saved_final(folder):
    recovered = recover_final(folder)
    if recovered is None:
        return None
    from three_d_rsi.rsi.store import write_new
    path = Path(folder) / 'verified-terminal-recovery.json'
    if path.exists():
        if json.loads(path.read_text()) != recovered['audit']:
            raise ValueError('Saved final evidence changed')
    else:
        write_new(path, recovered['audit'])
    return recovered['answer']
