"""Five successful interactions; failed API/format attempts use a separate budget."""
import contextlib,fcntl,io,json,threading,time
from pathlib import Path
POLICY=dict(revision='five-normal-separate-error-retries-1',normal_interactions=5,
    max_error_retries=3,max_failed_attempts=4,metadata_requests=5,
    close_after=2,final_after=4,historical_counts_retained=True,cache_reused=True)
class LimitReached(BaseException):pass

def read(path):return json.loads(path.read_text()) if path.exists() else {}

@contextlib.contextmanager
def ledger(directory):
    from three_d_rsi.rsi.store import atomic
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.request_guard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=directory/'request_guard.json';value=read(path)
        entries=value.setdefault('entries',{})
        for started in directory.glob('**/agent_attempts/*/wire/*/started.json'):
            key=str(started.parent.relative_to(directory));receipt=read(started.parent/'receipt.json')
            request=read(started.parent/'request.json');metadata=request.get('path','').split('?')[0].endswith('/count_tokens')
            if (started.parent/'format_rejected.json').exists():status='error'
            elif not receipt:status=entries.get(key,{}).get('status','error')
            elif metadata:status='metadata' if receipt.get('http_status')==200 else 'error'
            else:status='normal' if receipt.get('http_status')==200 and receipt.get('terminal') and receipt.get('identity_verified') else 'error'
            entries[key]=dict(status=status,metadata=metadata)
        try:yield value
        finally:
            value.update(policy=POLICY,normal=sum(e['status']=='normal' for e in entries.values()),
                failed=sum(e['status']=='error' for e in entries.values()),
                pending=sum(e['status']=='pending' and not e.get('metadata') for e in entries.values()))
            atomic(path,value)

def counts(value):
    entries=value['entries'].values()
    return (sum(e['status']=='normal' or e['status']=='pending' and not e.get('metadata') for e in entries),
            sum(e['status']=='error' for e in entries),
            sum(e.get('metadata') and e['status'] in {'metadata','pending'} for e in entries))

def inspect_budget(directory,recover=False):
    with ledger(directory) as value:
        if recover:
            for key,entry in list(value['entries'].items()):
                if entry['status']=='pending':
                    if (Path(directory)/key/'started.json').exists():entry['status']='error'
                    else:del value['entries'][key]
        return counts(value)

def reserve(directory,key,metadata=False):
    with ledger(directory) as value:
        normal,failed,ancillary=counts(value)
        if failed>=4:return False,normal,'error_retry_limit'
        if normal>=5:return False,normal,'normal_interaction_limit'
        if metadata and ancillary>=5:return False,normal,'metadata_request_limit'
        assert key not in value['entries'],'Wire request slot reused'
        value['entries'][key]=dict(status='pending',metadata=metadata)
        return True,normal,None

def settle(directory,key):
    # A reserved local request rejected before forwarding consumes no API quota.
    with ledger(directory) as value:
        entry=value['entries'][key]
        if entry['status']=='pending':
            if (Path(directory)/key/'started.json').exists():entry['status']='error'
            else:del value['entries'][key]

def reject_final(directory,folder):
    from three_d_rsi.rsi.store import write_new
    with ledger(directory) as value:
        prefix=str((Path(folder)/'wire').relative_to(directory))+'/'
        keys=[k for k,e in value['entries'].items() if k.startswith(prefix) and not e.get('metadata')]
        if keys and value['entries'][sorted(keys)[-1]]['status']=='normal':
            key=sorted(keys)[-1];path=Path(directory)/key/'format_rejected.json'
            if not path.exists():write_new(path,dict(type='InvalidFinalSubmission',counts_as_error=True))
            value['entries'][key]['status']='error'

def mark_limit(directory,reason):
    from three_d_rsi.rsi.store import atomic
    path=Path(directory)/'request_limit.json'
    if not path.exists():atomic(path,dict(reason=reason,policy=POLICY,unix=time.time()))

from three_d_rsi.rsi.batch_deployment.round_notice import body_with_notice
