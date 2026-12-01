"""Reuse the frozen credential boundary, checking the actual DeepSeek high wire."""
import io, json
from urllib.parse import urlsplit
from three_d_rsi.rsi.agent_relay import Relay as NativeRelay, events, audit_response
from three_d_rsi.rsi.store import atomic
from config import MODEL, MAX_TOKENS

def audit(path):
    result = audit_response(path, 'claude', MODEL)
    reasons = [e['delta']['stop_reason'] for e in events(path)
               if isinstance(e.get('delta'), dict) and e['delta'].get('stop_reason')]
    result['stop_reasons'] = reasons
    result['terminal'] = result['terminal'] and bool(reasons) and all(r in {'end_turn', 'tool_use'} for r in reasons)
    result['identity_verified'] = result['returned_models'] == [MODEL]
    usage = result.get('usage')
    if usage:
        # This gateway reports OpenAI prompt usage, including cache hits, inside Messages.
        # Its explicit billing total avoids double-counting cached input as Anthropic input.
        billing = usage.get('billing_usage', {})
        native = billing.get('openai_usage', {}) if billing.get('semantic') == 'openai' else {}
        if type(native.get('total_tokens')) is int:
            usage['total_tokens'] = native['total_tokens']
            usage['total_tokens_source'] = 'provider.billing_usage.openai_usage.total_tokens'
    return result

class Relay(NativeRelay):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, engine='claude', **kwargs)
        handler = self.server.RequestHandlerClass
        original = handler.do_POST
        relay = self
        def checked(request):
            if urlsplit(request.path).path == '/v1/messages':
                try:
                    length = int(request.headers.get('Content-Length', '0'))
                    if not 0 < length <= 64 * 1024**2:
                        request.send_error(413); return
                    raw = request.rfile.read(length)
                    body = json.loads(raw)
                    valid = (body.get('model') == MODEL and body.get('output_config', {}).get('effort') == 'high'
                             and body.get('thinking', {}).get('type') == 'enabled' and body.get('stream') is True
                             and type(body.get('max_tokens')) is int and 0 < body['max_tokens'] <= MAX_TOKENS)
                    if not valid:
                        atomic(relay.records / 'rejected-configuration.json', {'model': body.get('model'),
                            'thinking': body.get('thinking'), 'output_config': body.get('output_config'),
                            'max_tokens': body.get('max_tokens')})
                        request.send_error(400, 'Expected pinned DeepSeek model and enabled high reasoning'); return
                    previous = request.rfile
                    request.rfile = io.BytesIO(raw)
                    try: original(request)
                    finally: request.rfile = previous
                except (ValueError, TypeError):
                    request.send_error(400)
            else:
                # Files API is deliberately unavailable; the official adapter falls back
                # to inline RGB images. No arbitrary endpoint is forwarded upstream.
                original(request)
        handler.do_POST = checked

    def receipts(self):
        result = []
        for p in sorted(self.records.glob('*/receipt.json')):
            record = json.loads(p.read_text())
            if record.get('http_status') == 200 and (p.parent / 'response.sse').exists():
                before = record.get('terminal')
                record.update(audit(p.parent / 'response.sse'))
                if before and not record['terminal']: self.failed()
                atomic(p, record)
            result.append(record)
        return result
