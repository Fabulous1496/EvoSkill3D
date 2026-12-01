"""Explicit source-only RSI continuation with immutable old identities and receipts."""
import fcntl
from pathlib import Path
from .store import atomic,digest,read,write_new

def migrate(state,previous,expected):
    state=Path(state);target=expected['source']
    if target==previous:raise ValueError('Source epoch must name a different source')
    with (state/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        experiment=state/'experiment.json';campaign=state/'identity.json'
        old=read(experiment)
        if {k:v for k,v in old.items() if k!='source'}!={k:v for k,v in expected.items() if k!='source'}:
            raise ValueError('Continuation cannot change model, harness, dataset, profile or mode')
        identities={name:read(state/name) for name in ['experiment.json','identity.json']}
        if any(v.get('source') not in {previous,target} for v in identities.values()):raise ValueError('Previous source epoch does not match')
        directory=state/'source_epochs'/(previous+'-'+target);directory.mkdir(parents=True,exist_ok=True)
        for name,value in identities.items():
            backup=directory/name
            if not backup.exists():
                if value['source']!=previous:raise ValueError('Missing original source identity backup')
                write_new(backup,value)
            elif read(backup)['source']!=previous:raise ValueError('Source epoch backup mismatch')
        manifest=dict(previous=previous,current=target,previous_identity_hashes={k:digest(read(directory/k)) for k in identities},
            note='Explicit mixed-source continuation. Original responses, code, scores, learning, skip and retry budgets are retained; prior skips are not reset.')
        if not (directory/'migration.json').exists():write_new(directory/'migration.json',manifest)
        elif read(directory/'migration.json')!=manifest:raise ValueError('Source epoch receipt mismatch')
        for name,value in identities.items():atomic(state/name,dict(value,source=target))
        atomic(directory/'complete.json',dict(status='complete',**manifest))
