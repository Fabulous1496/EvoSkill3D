"""Controller boundaries, graph invariants and persistent training behavior."""
import copy
import json
from pathlib import Path
import pytest

from three_d_rsi.rsi.adapters import ReplayAdapter
from three_d_rsi.rsi.boundaries import feedback, snapshot_public, validate_manifest
from three_d_rsi.rsi.registry import DOMAINS, Registry, retrieve, seed_bundle, validate
from three_d_rsi.rsi.runtime import Controller, settings
from three_d_rsi.rsi.store import Library, digest, read, write_new


def skill(key='radial', domain='S4', parent=None):
    return dict(skill_id=key, home_library=domain, parent_id=parent or domain,
                kind='skill', title='radial geometry', method='Arrange using angles',
                conditions='radial layout', counterexamples='irregular layout',
                code='', dependencies=[], evidence_refs=['experience'])


def edge(bundle, a, b):
    return dict(endpoints=[a, b], weight=.8, provenance_refs=['content_prior'],
                node_version_refs={k: digest(bundle['skills'][k]) for k in [a, b]})


def task(tmp, name='asset', split='train', family='family'):
    public = tmp / name / 'public'
    public.mkdir(parents=True)
    (public / 'image.png').write_bytes(b'test-image')
    write_new(public / 'cameras.json', dict(category='HUMAN_LABEL_SENTINEL', cameras=[
        dict(camera_id='secret-name', image='image.png', projection='ORTHO',
             resolution=[32, 32], annotation='HUMAN_LABEL_SENTINEL')]))
    (public / 'instruction.txt').write_text('HUMAN_LABEL_SENTINEL')
    private = public.parent / 'private'
    private.mkdir()
    write_new(private / 'gt.json', dict(schema_version='rsi-gt-1.1', sentinel='PRIVATE_GT_SENTINEL'))
    (private / 'gt.npz').write_bytes(b'PRIVATE_GT_SENTINEL')
    return dict(task_id=name, split=split, family=family, public=str(public), gt=str(private),
                category='HUMAN_LABEL_SENTINEL')


class RecordingAdapter(ReplayAdapter):
    def __init__(self, propose=False):
        super().__init__(dict(codes=['x=1', 'x=2', 'x=3']))
        self.calls = []
        self.propose = propose

    def call(self, role, payload, directory, public=None):
        assert 'HUMAN_LABEL_SENTINEL' not in json.dumps(payload)
        assert 'PRIVATE_GT_SENTINEL' not in json.dumps(payload)
        self.calls.append((role, copy.deepcopy(payload)))
        if role == 'consolidate' and self.propose:
            node = skill(domain='S5')  # Model decides; asset label is irrelevant.
            node['evidence_refs'] = list(payload['experiences'])
            self.fixture['proposal'] = dict(upsert_skills=[node])
        return super().call(role, payload, directory, public)


def execute(code, public, output, **kwargs):
    output.mkdir()
    (output / 'prediction.blend').write_bytes(b'generated-test-submission')
    return dict(status='complete', seconds=.01)


def score(gt, pred, out, config, frozen):
    return dict(status='computed', calibration_status='development_not_calibrated',
                secret='PRIVATE_GT_SENTINEL', geometry=dict(surface=dict(global_=dict(
                    precision=.7, recall=.6, f1=.64, normalized_chamfer=.1)),
                    dimensions=dict(axes=[])))


@pytest.mark.parametrize('key,value', [('training_rounds_per_asset', 0), ('training_rounds_per_asset', True),
    ('training_rounds_per_asset', 2.5), ('early_stopping_enabled', True), ('promotion_enabled', True)])
def test_config_rejects_unusable_or_uncalibrated_settings(key, value):
    with pytest.raises(ValueError):
        settings({key: value})


def test_three_rounds_no_labels_and_resume(tmp_path):
    manifest = dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path)])
    adapter = RecordingAdapter(propose=True)
    controller = Controller(tmp_path / 'state', adapter, executor=execute, scorer=score)
    original = digest(controller.registry.get())
    result = controller.run(manifest, 'first')
    assert len(result['episodes'][0]['rounds']) == 3
    assert len(list((tmp_path / 'state/library/experiences').glob('*.json'))) == 3
    assert [p['round'] for r, p in adapter.calls if r == 'actor'] == [1, 2, 3]
    assert [p['previous'] for r, p in adapter.calls if r == 'actor'][1]['code'] == 'x=1'
    receipt = read(tmp_path / 'state/runs/first/window_final/receipt.json')
    candidate = controller.registry.get(receipt['candidate'])
    assert candidate['skills']['radial']['home_library'] == 'S5'
    assert digest(controller.registry.get()) == original
    assert receipt['published'] is False
    count = len(adapter.calls)
    assert controller.run(manifest, 'first') == result
    assert len(adapter.calls) == count


@pytest.mark.parametrize('split', ['test', 'dev'])
def test_heldout_never_learns_or_receives_scores(tmp_path, split):
    adapter = RecordingAdapter()
    controller = Controller(tmp_path / 'state', adapter, executor=execute, scorer=score)
    result = controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path, split=split)]), 'heldout')
    assert len(result['episodes'][0]['rounds']) == 1
    assert [r for r, _ in adapter.calls] == ['plan', 'actor']
    assert not (tmp_path / 'state/library/experiences').exists()
    assert 'scores' not in json.dumps(adapter.calls)


def test_failed_code_still_receives_training_feedback(tmp_path):
    adapter = RecordingAdapter()
    adapter.fixture['codes'] = ['invalid Python $$$']
    def forbidden(*a, **kw):
        pytest.fail('Invalid syntax should never execute or score')
    controller = Controller(tmp_path / 'state', adapter, executor=forbidden, scorer=forbidden)
    result = controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path)]), 'failed')
    assert all(r['execution_status'] == 'syntax_error' for r in result['episodes'][0]['rounds'])
    assert len([r for r, _ in adapter.calls if r == 'evolver']) == 3


def test_graph_cross_tree_and_dependency_closure():
    bundle = seed_bundle()
    bundle['skills']['radial'] = skill()
    bundle['skills']['placement'] = skill('placement', 'S5')
    bundle['skills']['placement']['title'] = 'position'
    bundle['tools']['coordinate_helper'] = dict(code='def identity(x): return x', dependencies=[])
    bundle['skills']['placement']['dependencies'] = ['coordinate_helper']
    bundle['edges'] = [edge(bundle, 'radial', 'placement')]
    context = retrieve(bundle, ['radial'], entries=1)
    assert {'radial', 'placement'} <= set(context['skills'])
    assert 'coordinate_helper' in context['tools']
    assert context['edges']
    with pytest.raises(ValueError, match='not truncated'):
        retrieve(bundle, ['radial'], max_chars=5)


@pytest.mark.parametrize('failure', ['tree_cycle', 'dependency_cycle', 'dangling', 'typed_edge', 'stale_edge'])
def test_invalid_graph_rejected(failure):
    bundle = seed_bundle()
    bundle['skills']['a'] = skill('a')
    bundle['skills']['b'] = skill('b')
    bundle['edges'] = [edge(bundle, 'a', 'b')]
    if failure == 'tree_cycle':
        bundle['skills']['a']['parent_id'] = 'b'
        bundle['skills']['b']['parent_id'] = 'a'
    elif failure == 'dependency_cycle':
        bundle['skills']['a']['dependencies'] = ['b']
        bundle['skills']['b']['dependencies'] = ['a']
    elif failure == 'dangling':
        bundle['skills']['a']['dependencies'] = ['missing']
    elif failure == 'typed_edge':
        bundle['edges'][0]['type'] = 'transfer'
    else:
        bundle['skills']['a']['method'] = 'changed implementation'
    with pytest.raises(ValueError):
        validate(bundle)


def test_bundle_immutable_and_stale_publish_rejected(tmp_path):
    registry = Registry(tmp_path)
    parent = registry.initialize()
    candidate = registry.candidate(parent, dict(upsert_skills=[skill()]), ['experience'])
    proof=dict(parent=parent,candidate=candidate,dev_manifest='offline-fixture',score_hashes={'fixture':True})
    decision=dict(decision='accept',reason='Offline registry unit test')
    registry.publish(candidate, parent,evidence=proof,decision=decision)
    with pytest.raises(ValueError, match='Stale parent'):
        registry.publish(candidate, parent,evidence=proof,decision=decision)
    path = tmp_path / 'bundles' / (candidate + '.json')
    modified = read(path)
    modified['skills']['radial']['method'] = 'tampered'
    path.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match='hash'):
        registry.get(candidate)


def test_patch_cannot_change_fixed_kernel_or_invent_evidence(tmp_path):
    registry = Registry(tmp_path)
    parent = registry.initialize()
    with pytest.raises(ValueError, match='controller'):
        registry.candidate(parent, dict(evaluator='changed'), [])
    with pytest.raises(ValueError, match='evidence'):
        registry.candidate(parent, dict(upsert_skills=[skill()]), [])


def test_family_split_disjoint(tmp_path):
    tasks = [task(tmp_path, 'a'), task(tmp_path, 'b', 'test')]
    with pytest.raises(ValueError, match='Family leaks'):
        validate_manifest(dict(schema_version='rsi-tasks-0.1', tasks=tasks))


def test_public_snapshot_filters_annotations_and_prevents_path_escape(tmp_path):
    source = task(tmp_path)['public']
    destination = tmp_path / 'snapshot'
    snapshot_public(source, destination)
    assert 'HUMAN_LABEL_SENTINEL' not in ''.join(p.read_text() for p in destination.glob('*.json'))
    manifest = read(Path(source) / 'cameras.json')
    manifest['cameras'][0]['image'] = '../private/gt.json'
    (Path(source) / 'cameras.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='escapes'):
        snapshot_public(source, tmp_path / 'bad')


def test_feedback_never_copies_raw_diagnostics():
    result = feedback(dict(status='computed', geometry=dict(
        surface=dict(global_=dict(f1=.7, tau_m=123, normalized_chamfer=.05)),
        dimensions=dict(axes=[dict(axis='x', absolute_relative_error=.1, gt_size=321)]),
        relative_structure=dict(status='computed', mean_normalized_error=.2, pairs=['SECRET'])),
        versions=dict(gt_path='SECRET'), category='SECRET'))
    assert 'SECRET' not in json.dumps(result)
    assert 'gt_size' not in json.dumps(result)
    assert result['metrics']['normalized_chamfer'] == .05
    assert 'structure_error' not in result['metrics']


def test_library_rejects_test_records_and_detects_mutation(tmp_path):
    library = Library(tmp_path)
    with pytest.raises(ValueError):
        library.append(dict(split='test'))
    key = library.append(dict(split='train', lesson='failure'))
    (tmp_path / 'experiences' / (key + '.json')).write_text('{}')
    with pytest.raises(ValueError):
        library.get(key)


def test_budget_stops_without_extra_calls(tmp_path):
    adapter = RecordingAdapter()
    controller = Controller(tmp_path / 'state', adapter, dict(max_role_calls=1), executor=execute, scorer=score)
    with pytest.raises(RuntimeError, match='budget'):
        controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path)]), 'budget')
    assert len(adapter.calls) == 1


def test_frozen_config_cannot_change_on_resume(tmp_path):
    manifest = dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path)])
    Controller(tmp_path / 'state', RecordingAdapter(), executor=execute, scorer=score).run(manifest, 'run')
    with pytest.raises(ValueError, match='configuration changed'):
        Controller(tmp_path / 'state', RecordingAdapter(), dict(training_rounds_per_asset=2),
                   executor=execute, scorer=score).run(manifest, 'run')


@pytest.mark.parametrize('alias', [False, True])
def test_split_leakage_across_separate_runs_is_rejected(tmp_path, alias):
    item = task(tmp_path)
    controller = Controller(tmp_path / 'state', RecordingAdapter(), executor=execute, scorer=score)
    controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[item]), 'train')
    item.update(split='test')
    if alias:
        item.update(task_id='alias', family='another-family')
    with pytest.raises(ValueError, match='Split leakage'):
        controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[item]), 'test')


def test_candidate_runs_in_dev_without_publication(tmp_path):
    controller = Controller(tmp_path / 'state', RecordingAdapter(), executor=execute, scorer=score)
    parent = digest(controller.registry.get())
    candidate = controller.registry.candidate(parent, dict(upsert_skills=[skill()]), ['experience'])
    result = controller.run(dict(schema_version='rsi-tasks-0.1', tasks=[task(tmp_path, split='dev')]), 'candidate', candidate)
    assert result['bundle'] == candidate
    assert digest(controller.registry.get()) == parent
    assert not (tmp_path / 'state/library/experiences').exists()


def test_association_patch_binds_versions_on_controller(tmp_path):
    registry = Registry(tmp_path)
    parent = registry.initialize()
    candidate = registry.candidate(parent, dict(upsert_skills=[skill('a'), skill('b', 'S5')],
        edges=[dict(endpoints=['a', 'b'], weight=.5, provenance_refs=['content_prior'])]), ['experience'])
    bundle = registry.get(candidate)
    assert bundle['edges'][0]['node_version_refs']['a'] == digest(bundle['skills']['a'])


def test_controller_freezes_gt_selected_protocol_before_resume(tmp_path):
    t=task(tmp_path)
    (Path(t['gt'])/'gt.json').write_text(json.dumps(dict(schema_version='rsi-gt-1.1',sentinel='PRIVATE_GT_SENTINEL')))
    controller=Controller(tmp_path/'state', RecordingAdapter(), executor=execute, scorer=score)
    manifest=dict(schema_version='rsi-tasks-0.1',tasks=[t])
    controller.run(manifest,'new')
    frozen=tmp_path/'state/runs/new/evaluator.json'
    cfg=read(frozen)
    assert cfg['schema_version']=='numeric-six-1.2' and cfg['sharp_relative_tau']==.01
    cfg['sharp_relative_tau']=.001
    frozen.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='Evaluator changed'):
        controller.run(manifest,'new')


def test_controller_rejects_legacy_gt_protocol(tmp_path):
    a=task(tmp_path,'first',family='first')
    b=task(tmp_path,'second',family='second')
    (Path(b['gt'])/'gt.json').write_text(json.dumps(dict(schema_version='rsi-gt-1.0')))
    c=Controller(tmp_path/'state',RecordingAdapter(),executor=execute,scorer=score)
    with pytest.raises(ValueError,match='versioned release GT'):
        c.run(dict(schema_version='rsi-tasks-0.1',tasks=[a,b]),'mixed')

def test_evolver_receives_global_local_f1_and_detail_without_private_regions(tmp_path):
    def measured(*args):
        return dict(status='computed',geometry=dict(
            surface=dict(global_={'f1':.8},regions=[{'region_id':0,'gt_area_fraction':.25,'f1':.2,'secret':'PRIVATE_GT_SENTINEL'},
                                                  {'region_id':1,'gt_area_fraction':.75,'f1':.8}]),
            detail={'combined':{'score':.4},
                    'sharp_edges':{'regions':[{'region_id':0,'f1':.25},{'region_id':1,'f1':1.}]},
                    'curvature':{'regions':[{'region_id':0,'score':.36},{'region_id':1,'score':.81}]}}))
    adapter=RecordingAdapter()
    controller=Controller(tmp_path/'state',adapter,executor=execute,scorer=measured)
    controller.run(dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)]),'feedback')
    payloads=[payload['scores'] for role,payload in adapter.calls if role=='evolver']
    assert len(payloads)==3
    for payload in payloads:
        assert len(payload['metrics'])==6
        assert payload['metrics']['surface_f1']==.8
        assert payload['metrics']['detail_score']==.4
        assert payload['auxiliary_metrics']['local_surface_f1']==pytest.approx(.65)
        assert 'PRIVATE_GT_SENTINEL' not in str(payload)
        regions=payload['regional_feedback']
        assert len(regions)==2
        assert set(regions[0])=={'region_id','area_weight','surface_f1','edge_f1','curvature_score','detail_score','location'}
        assert regions[0]['detail_score']==pytest.approx(.3) and regions[1]['detail_score']==pytest.approx(.9)
        assert regions[0]['area_weight']==.25
        assert regions[0]['surface_f1']==.2 and regions[0]['edge_f1']==.25 and regions[0]['curvature_score']==.36
