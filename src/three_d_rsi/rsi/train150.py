"""Versioned, label-blind learning subset; never rewrite the released dataset."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
from .store import digest

SEED = 'official-agent-train150-v1-20261107'
CATEGORIES = ('s1', 's2', 's3', 's4', 's5')


def indices(dataset):
    paths = {s: Path(dataset)/'metadata/all'/f'{s}.jsonl' for s in ('train','test')}
    rows = {s: [json.loads(line) for line in p.read_text().splitlines() if line.strip()] for s,p in paths.items()}
    hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s,p in paths.items()}
    return rows, hashes


def build(dataset):
    rows, hashes = indices(dataset)
    assert len(rows['train']) == 261 and len(rows['test']) == 739, 'Expected v1.1-lite indices'
    assert all(r['category'] in CATEGORIES for r in rows['train']), 'Hard must never enter Train'
    pools = {c: sorted([r for r in rows['train'] if r['category']==c],
                      key=lambda r: hashlib.sha256((SEED+'\0'+r['id']).encode()).hexdigest())[:30] for c in CATEGORIES}
    assert all(len(p)==30 for p in pools.values())
    ordered = [pools[c][i] for i in range(30) for c in CATEGORIES]
    ids = {r['id'] for r in ordered}
    compact = lambda r: {k:r[k] for k in ('id','family','category')}
    train = [dict(compact(r), number=f'TR{i+1:03d}', skill_number=f"{r['category'].upper()}-{i//5+1:02d}") for i,r in enumerate(ordered)]
    excluded = [compact(r) for r in rows['train'] if r['id'] not in ids]
    spec = dict(schema_version='official-agent-train150-1', seed=SEED,
                selection='sha256(seed + NUL + original_id), first 30 per original non-Hard Train category; interleave S1-S5',
                source_index_sha256=hashes, partitions=dict(train=train, excluded=excluded),
                test_policy='original_739_unchanged', train_attempts_including_initial=3)
    validate(dataset,spec)
    return spec


def validate(dataset, spec):
    rows, hashes = indices(dataset)
    if spec.get('schema_version') != 'official-agent-train150-1' or hashes != spec['source_index_sha256']:
        raise ValueError('Wrong subset schema or dataset index hash')
    train, excluded = spec['partitions']['train'],spec['partitions']['excluded']
    original = {r['id']:r for r in rows['train']}
    all_ids=[r['id'] for r in train+excluded]
    if len(all_ids)!=261 or len(set(all_ids))!=261 or set(all_ids)!=set(original):
        raise ValueError('Train150 and excluded111 must exactly partition original Train261')
    if len(train)!=150 or collections.Counter(r['category'] for r in train)!=dict.fromkeys(CATEGORIES,30):
        raise ValueError('Require exactly 30 each of S1-S5 and no Hard training')
    if [r['number'] for r in train] != [f'TR{i:03d}' for i in range(1,151)]:
        raise ValueError('Training numbers must be unique consecutive TR001-TR150')
    for row in train+excluded:
        if any(row[k]!=original[row['id']][k] for k in ('family','category')):
            raise ValueError('Subset labels/families disagree with official index')
    if len(rows['test'])!=739 or len({r['id'] for r in rows['test']})!=739:
        raise ValueError('Original Test739 required')
    if {r['family'] for r in train} & {r['family'] for r in rows['test']}:
        raise ValueError('Family leaks into Test')
    if spec.get('train_attempts_including_initial')!=3 or spec.get('test_policy')!='original_739_unchanged':
        raise ValueError('Unexpected learning/evaluation protocol')
    return dict(train=150, excluded=111, test=739, hard_test=sum(r['category']=='hardset' for r in rows['test']),partition_hash=digest(spec))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    spec=build(a.dataset)
    (a.output/'partition.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    with (a.output/'train_number_map.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['number','skill_number','id','category','family']);w.writeheader();w.writerows(spec['partitions']['train'])
    (a.output/'validation.json').write_text(json.dumps(validate(a.dataset,spec),indent=2)+'\n')
    print(json.dumps(validate(a.dataset,spec)))

if __name__=='__main__':main()
