from contextlib import contextmanager
import fcntl
import io
import json
from pathlib import Path
import threading
import time


@contextmanager
def ledger(directory, limits):
    from three_d_rsi.rsi.store import atomic
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.request_guard.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = directory / 'request_guard.json'
        value = json.loads(path.read_text()) if path.exists() else dict(limits=limits, entries={})
        if value['limits'] != limits:
            raise ValueError('Persistent request limits changed')
        for started in directory.glob('**/wire/*/started.json'):
            key = str(started.parent.relative_to(directory))
            receipt = started.parent / 'receipt.json'
            if receipt.exists():
                row = json.loads(receipt.read_text())
                valid = row.get('http_status') == 200 and row.get('terminal') and row.get('identity_verified')
                status = 'normal' if valid else 'error'
            else:
                status = value['entries'].get(key, {}).get('status', 'error')
            if (started.parent / 'format_rejected.json').exists():
                status = 'error'
            value['entries'][key] = dict(status=status)
        try:
            yield value
        finally:
            value.update(normal=sum(row['status'] == 'normal' for row in value['entries'].values()),
                         failed=sum(row['status'] == 'error' for row in value['entries'].values()),
                         pending=sum(row['status'] == 'pending' for row in value['entries'].values()))
            atomic(path, value)


def inspect_budget(directory, limits, recover=False):
    with ledger(directory, limits) as value:
        if recover:
            for key, row in list(value['entries'].items()):
                if row['status'] == 'pending':
                    if (Path(directory) / key / 'started.json').exists():
                        row['status'] = 'error'
                    else:
                        del value['entries'][key]
        return (sum(row['status'] in {'normal', 'pending'} for row in value['entries'].values()),
                sum(row['status'] == 'error' for row in value['entries'].values()))


def reserve(directory, limits, key):
    with ledger(directory, limits) as value:
        normal = sum(row['status'] in {'normal', 'pending'} for row in value['entries'].values())
        failed = sum(row['status'] == 'error' for row in value['entries'].values())
        if normal >= limits['normal'] or failed >= limits['failed']:
            return False, normal
        if key in value['entries']:
            raise ValueError('Wire request slot reused')
        value['entries'][key] = dict(status='pending')
        return True, normal


def reject_final(directory, limits, folder):
    from three_d_rsi.rsi.store import write_new
    with ledger(directory, limits) as value:
        prefix = str((Path(folder) / 'wire').relative_to(directory)) + '/'
        keys = sorted(key for key in value['entries'] if key.startswith(prefix))
        if keys and value['entries'][keys[-1]]['status'] == 'normal':
            path = Path(directory) / keys[-1] / 'format_rejected.json'
            if not path.exists():
                write_new(path, dict(type='InvalidFinalFormat', counts_as_error=True))
            value['entries'][keys[-1]]['status'] = 'error'


def bounded_relay(parent, directory, limits, *, code_only=False, max_tokens=128000):
    class Bounded(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            original = self.server.RequestHandlerClass.do_POST
            owner = self
            admission = threading.Lock()

            def bounded(handler):
                if handler.path.split('?')[0] != '/v1/responses':
                    return original(handler)
                length = int(handler.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024**2:
                    return handler.send_error(413)
                raw = handler.rfile.read(length)
                try:
                    body = json.loads(raw)
                except ValueError:
                    return handler.send_error(400)
                if body.get('model') != owner.model:
                    return handler.send_error(403)
                key = str((owner.records / f'{owner.count:04d}').relative_to(directory))
                allowed, used = reserve(directory, limits, key)
                if not allowed:
                    from three_d_rsi.rsi.store import atomic
                    atomic(Path(directory) / 'request_limit.json', dict(limits=limits, unix=time.time()))
                    return handler.send_error(400, 'Persistent request budget exhausted; no upstream request')
                notice = (f'Budget: at most {limits["normal"]} normal requests total, '
                          f'this is request {used + 1}. Tool replies consume normal requests. '
                          'Normal budget persists across sessions and restarts. ')
                if used + 1 == limits['normal']:
                    notice += 'LAST normal request: return the complete final answer now; no continuation is available. '
                if code_only:
                    body.pop('tools', None)
                    body['input'] = [item for item in body.get('input', []) if item.get('type') != 'additional_tools']
                    body['tool_choice'] = 'none'
                body['instructions'] = (body.get('instructions') or '') + '\n' + notice
                body['max_output_tokens'] = max_tokens
                data = json.dumps(body).encode()
                handler.rfile = io.BytesIO(data)
                handler.headers.replace_header('Content-Length', str(len(data)))
                try:
                    return original(handler)
                finally:
                    with ledger(directory, limits) as value:
                        if value['entries'][key]['status'] == 'pending':
                            if (Path(directory) / key / 'started.json').exists():
                                value['entries'][key]['status'] = 'error'
                            else:
                                del value['entries'][key]

            def serialized(handler):
                with admission:
                    return bounded(handler)

            self.server.RequestHandlerClass.do_POST = serialized
    return Bounded
