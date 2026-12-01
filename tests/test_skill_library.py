import copy
from three_d_rsi.rsi.store import SkillLibrary,digest
from three_d_rsi.rsi.registry import Registry,seed_bundle,retrieve,DOMAINS,validate
from test_rsi import skill

def test_shared_library_five_trees_and_graph_share_one_foundation_node(tmp_path):
    bundle=seed_bundle();assert len([x for x in bundle['skills'].values() if x['kind']=='category'])==5
    bundle['skills']['shape']=skill('shape','S2');bundle['skills']['layout']=skill('layout','S5')
    bundle['skills']['shape']['title']='shape geometry'
    bundle['skills']['layout']['title']='layout composition'
    for key in ['shape','layout']:bundle['skills'][key]['dependencies']=['basic_primitives']
    nodes={**bundle['skills'],**bundle['tools']}
    bundle['edges']=[dict(endpoints=['shape','layout'],weight=.9,provenance_refs=['content_prior'],node_version_refs={k:digest(nodes[k]) for k in ['shape','layout']}),
        dict(endpoints=['shape','basic_primitives'],weight=.8,provenance_refs=['content_prior'],node_version_refs={k:digest(nodes[k]) for k in ['shape','basic_primitives']})]
    validate(bundle);library=SkillLibrary(tmp_path);refs=library.index_skills(bundle)
    assert library.get_skill(refs['basic_primitives'])['kind']=='shared'
    context=retrieve(bundle,['shape'],entries=1)
    assert {'shape','layout'}<=set(context['skills'])
    assert len([k for k in context['tools'] if k=='basic_primitives'])==1
    assert len(list((tmp_path/'shared_bundles').glob('*.json')))==1
    assert library.index_skills(bundle)==refs

def test_skill_library_keeps_immutable_ordered_training_trajectory(tmp_path):
    library=SkillLibrary(tmp_path)
    refs=[library.append(dict(split='train',round=i,code='pass',scores={'metrics':{}},feedback='check',lesson='example')) for i in [1,2,3]]
    ref=library.append_trajectory(dict(split='train',experience_refs=refs,bundle_hash='fixture'))
    assert [r['round'] for r in library.trajectory(ref)['experiences']]==[1,2,3]
    import pytest
    with pytest.raises(ValueError):library.append_trajectory(dict(split='test',experience_refs=refs))
    with pytest.raises(ValueError):library.append_trajectory(dict(split='train',experience_refs=refs[::-1]))
