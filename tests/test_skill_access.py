"""Controlled retrieval ablations and immutable run snapshots."""
import copy
import json
from pathlib import Path
import pytest
from three_d_rsi.rsi.access import visible_bundle, check_proposal
from three_d_rsi.rsi.registry import seed_bundle, retrieve, DOMAINS
from three_d_rsi.rsi.runtime import Controller, settings
from three_d_rsi.rsi.store import digest, read
from test_rsi import skill, edge, task, RecordingAdapter, execute, score


def bundle_fixture():
    b = seed_bundle()
    for key, domain in [('shape', 'S2'), ('child', 'S2'), ('layout', 'S5'), ('dependent', 'S3')]:
        b['skills'][key] = skill(key, domain)
        b['skills'][key].update(title=key, method='', conditions='', code=f'{key}_value = 1')
    b['skills']['child']['parent_id'] = 'shape'
    b['tools']['bridge'] = dict(code='bridge_value = 1', dependencies=['shape'])
    b['skills']['dependent']['dependencies'] = ['bridge']
    b['edges'] = [edge(b, 'shape', 'layout')]
    return b


@pytest.mark.parametrize('access', [{'disabled_trees':['S2']}, {'disabled_nodes':['shape']}])
def test_mask_removes_subtree_dependencies_and_graph_bypass(access):
    b = bundle_fixture(); before = copy.deepcopy(b)
    view, receipt = visible_bundle(b, access)
    blocked = {'shape', 'child', 'bridge', 'dependent'}
    assert blocked <= set(receipt['blocked'])
    for query in ['layout', 'shape', 'dependent', 'child']:
        context = retrieve(b, [query], access=access)
        assert not blocked & (set(context['skills']) | set(context['tools']) | set(context['selected']))
        assert not context['edges']
        assert 'basic_primitives' in context['tools']
    assert 'layout' in retrieve(b, ['layout'], access=access)['skills']
    assert b == before
    restored = retrieve(b, ["shape"], access={"disabled_trees":[], "disabled_nodes":[]})
    assert "shape" in restored["skills"] and restored["skills"]["shape"] == before["skills"]["shape"]


def test_shared_foundation_can_be_disabled_and_dependents_pruned():
    b = bundle_fixture(); b['skills']['layout']['dependencies'] = ['basic_primitives']; b['edges'] = []
    context = retrieve(b, ['layout'], access={'disabled_nodes':['basic_primitives']})
    assert 'basic_primitives' not in context['tools'] and 'layout' not in context['skills']


def test_graph_and_all_expansion_controls_are_distinct():
    b = seed_bundle()
    b['skills']['shape'] = skill('shape', 'S2'); b['skills']['shape'].update(title='shape', method='', conditions='')
    b['skills']['layout'] = skill('layout', 'S5'); b['skills']['layout'].update(title='layout', method='', conditions='')
    b['tools']['helper'] = dict(code='pass', dependencies=[])
    b['skills']['shape']['dependencies'] = ['helper']
    b['edges'] = [edge(b, 'shape', 'layout')]
    assert 'layout' in retrieve(b, ['shape'])['skills']
    no_graph = retrieve(b, ['shape'], access={'graph_enabled':False})
    assert 'layout' not in no_graph['skills'] and not no_graph['edges']
    direct = retrieve(b, ['shape'], access={'expansion_hops':0})
    assert set(direct['skills']) == {'shape'} and 'helper' in direct['tools']


def test_all_trees_off_keeps_shared_library_only():
    context = retrieve(bundle_fixture(), ['shape layout dependent'], access={'disabled_trees':list(DOMAINS)})
    assert context['skills'] == {} and context['domains'] == {} and context['edges'] == []
    assert 'basic_primitives' in context['tools'] and 'bridge' not in context['tools']


@pytest.mark.parametrize('value', [dict(disabled_trees=['S6']),dict(disabled_trees='S2'),
    dict(disabled_nodes=['shape','shape']),dict(graph_enabled=1),dict(expansion_hops=True),
    dict(expansion_hops=-1),dict(expansion_hops=9),dict(unknown=True)])
def test_access_typos_are_rejected(value):
    with pytest.raises(ValueError): settings({'skill_access':value})


def test_unknown_node_rejected_before_any_call(tmp_path):
    a = RecordingAdapter(); c = Controller(tmp_path/'state', a, {'skill_access':{'disabled_nodes':['typo']}}, executor=execute, scorer=score)
    with pytest.raises(ValueError, match='Unknown disabled'): c.run(dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path)]),'unknown')
    assert a.calls == []


def test_controller_masks_all_roles_materialized_code_and_resume(tmp_path):
    adapter = RecordingAdapter(); config = {'skill_access':{'disabled_trees':['S2']}}
    c = Controller(tmp_path/'state', adapter, config, executor=execute, scorer=score)
    parent = digest(c.registry.get()); b = bundle_fixture(); b['parent'] = parent
    b['skills']['shape']['method'] = 'FORBIDDEN_SKILL_BODY_SENTINEL'
    # Rebind graph versions after changing text.
    b['edges'] = [edge(b,'shape','layout')]
    candidate=c.registry.put(b)
    c.registry.publish(candidate, parent, evidence=dict(parent=parent,candidate=candidate,dev_manifest='offline-fixture',score_hashes={'fixture':True}),decision=dict(decision='accept',reason='Offline access unit test'))
    manifest = dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)])
    c.run(manifest,'masked')
    assert 'FORBIDDEN_SKILL_BODY_SENTINEL' not in json.dumps(adapter.calls)
    actors = [p for r,p in adapter.calls if r=='actor']; assert len(actors)==3
    for p in actors: assert 'shape' not in p['skill_context']['skills']
    for path in (tmp_path/'state/runs/masked').glob('episode_*/round_*/input/skills/*'):
        assert 'FORBIDDEN_SKILL_BODY_SENTINEL' not in path.read_text()
        assert path.name not in {'shape.py','child.py','bridge.py','dependent.py'}
    assert 'shape' in read(tmp_path/'state/runs/masked/skill_access.json')['blocked']
    with pytest.raises(ValueError,match='configuration changed'):
        Controller(tmp_path/'state',RecordingAdapter(),executor=execute,scorer=score).run(manifest,'masked')


def test_two_training_assets_do_not_adopt_staged_candidate(tmp_path):
    a = RecordingAdapter(propose=True)
    c = Controller(tmp_path/'state',a,{'consolidation_assets':1},executor=execute,scorer=score)
    original = digest(c.registry.get())
    result = c.run(dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path,'one'),task(tmp_path,'two')]),'frozen')
    assert all(e['bundle_hash']==original for e in result['episodes'])
    actors = [p for r,p in a.calls if r=='actor']; assert len(actors)==6
    assert all('radial' not in p['skill_context']['skills'] for p in actors)
    receipt = read(tmp_path/'state/runs/frozen/window_0001/receipt.json')
    assert 'radial' in c.registry.get(receipt['candidate'])['skills']
    assert digest(c.registry.get()) == original and result['candidates_published']==0


def test_masked_tree_cannot_receive_candidate_changes():
    b = bundle_fixture()
    for proposal in [dict(upsert_skills=[skill('new','S2')]),dict(remove_skills=['shape']),
                     dict(tools={'new_tool':dict(code='pass',dependencies=['bridge'])}),
                     dict(edges=[dict(endpoints=['shape','layout'])])]:
        with pytest.raises(ValueError,match='disabled'): check_proposal(proposal,b,{'disabled_trees':['S2']})
