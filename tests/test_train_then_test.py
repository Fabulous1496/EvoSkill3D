"""Train updates must precede a frozen, non-learning final Test phase."""
from pathlib import Path
import pytest
from test_campaign import Autonomous, manifest
from test_rsi import task, execute, score
from three_d_rsi.rsi.campaign import Campaign
from three_d_rsi.rsi.store import read


def make(tmp_path, test_calls=4):
    items = dict(train=manifest(task(tmp_path, 'a', family='a')),
                 test=manifest(task(tmp_path, 't', split='test', family='t')))
    items['train']['tasks'].append(task(tmp_path, 'b', family='b'))
    items['test']['tasks'].append(task(tmp_path, 'u', split='test', family='u'))
    adapter = Autonomous(stop=True)
    campaign = Campaign(tmp_path/'campaign', adapter, items, {'fixture':'offline'},
        dict(max_role_calls=100, max_test_role_calls=test_calls),
        controller_kwargs=dict(executor=execute, scorer=score))
    return campaign, adapter


def test_training_updates_then_frozen_test_and_idempotent_resume(tmp_path):
    c, a = make(tmp_path)
    original = a.call
    observed = []
    def checked(role, payload, directory, public=None):
        in_test = Path(directory).is_relative_to(c.root/'test')
        if in_test:
            assert (c.root/'training_complete.json').exists()
            assert len(list((c.root/'steps').glob('*/complete.json'))) == 2
            assert role in {'plan', 'actor'}
            if role == 'actor':
                assert payload['previous'] is None and payload['round'] == 1
            observed.append(role)
        return original(role, payload, directory, public)
    a.call = checked
    result = c.run()
    assert result['status'] == 'complete'
    assert observed == ['plan', 'actor', 'plan', 'actor']
    assert not (c.root/'dev').exists()
    assert not [r for r, _ in a.calls if r == 'select']
    publications = list((c.root/'train/registry/publications').glob('*.json'))
    assert len(publications) == 2
    assert all(read(p)['evidence']['kind'] == 'training_experiences' for p in publications)
    runs = c.root/'train/runs'
    assert read(runs/'task-0000/protocol.json')['initial_bundle'] != read(runs/'task-0001/protocol.json')['initial_bundle']
    summary = read(c.root/'test_summary.json')
    assert summary['tasks'] == 2 and summary['learning_enabled'] is False
    assert summary['bundle'] == result['bundle']
    assert not list((c.root/'test/library/experiences').glob('*.json'))
    count = len(a.calls)
    assert c.run() == result and len(a.calls) == count


def test_training_publication_crash_reuses_proposal_without_dev(tmp_path, monkeypatch):
    c, a = make(tmp_path)
    publish = c.registry.publish
    def interrupted(*args, **kwargs):
        publish(*args, **kwargs)
        raise RuntimeError('publication saved before crash')
    monkeypatch.setattr(c.registry, 'publish', interrupted)
    with pytest.raises(RuntimeError, match='before crash'):
        c.run()
    assert not (c.root/'test/runs').exists()
    first_calls = len(a.calls)
    monkeypatch.setattr(c.registry, 'publish', publish)
    c.run()
    assert len(a.calls) == first_calls + 8  # second Train: 4 roles; two Test items: 4 roles
    assert len(list((c.root/'train/registry/publications').glob('*.json'))) == 2


def test_early_test_rejected_and_test_budget_survives_resume(tmp_path):
    c, a = make(tmp_path, test_calls=1)
    with pytest.raises(ValueError, match='Complete all Train'):
        c.evaluate_test()
    for _ in range(2):
        with pytest.raises(RuntimeError, match='role-call budget'):
            c.run()
    assert len(list((c.root/'test/calls').glob('*.json'))) == 1
    assert len(list((c.root/'steps').glob('*/complete.json'))) == 2
    assert not (c.root/'test_summary.json').exists()
