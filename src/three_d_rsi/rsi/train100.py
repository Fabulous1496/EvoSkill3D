"""Train100: the first 20 tasks per skill from the historical fixed Train150 draw."""
import argparse
import csv
import json
from pathlib import Path
from .store import digest
from .train150 import SEED, build as build150, indices


def build(dataset):
    # Reuse the historical seed/ranking, without rewriting the dataset or Train150.
    previous = build150(dataset)
    train = previous['partitions']['train'][:100]
    selected = {row['id'] for row in train}
    rows, hashes = indices(dataset)
    excluded = [{k: row[k] for k in ('id', 'family', 'category')}
                for row in rows['train'] if row['id'] not in selected]
    return dict(schema_version='official-agent-train100-1', seed=SEED,
                selection='sha256(seed + NUL + original_id), first 20 per original non-Hard Train category; interleave S1-S5; fixed prefix of Train150',
                source_index_sha256=hashes, partitions=dict(train=train, excluded=excluded),
                test_policy='original_739_unchanged', train_attempts_including_initial=3)


def validate(dataset, spec):
    _, hashes = indices(dataset)
    if spec.get('schema_version') != 'official-agent-train100-1' or spec.get('source_index_sha256') != hashes:
        raise ValueError('Wrong subset schema or dataset index hash')
    # Exact equality binds selection, order, IDs, numbering, categories, families,
    # exclusions and attempts. Arbitrary replacements cannot silently change a run.
    if spec != build(dataset):
        raise ValueError('Train100 partition must match the fixed 20-per-skill selection and protocol')
    rows, _ = indices(dataset)
    return dict(train=100, excluded=161, test=739,
                hard_test=sum(r['category'] == 'hardset' for r in rows['test']),
                partition_hash=digest(spec))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    spec = build(a.dataset)
    result = validate(a.dataset, spec)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'partition.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2)+'\n')
    with (a.output/'train_number_map.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['number','skill_number','id','category','family'])
        w.writeheader(); w.writerows(spec['partitions']['train'])
    (a.output/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
