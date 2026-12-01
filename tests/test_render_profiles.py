import copy
import pytest
from three_d_rsi.render_profiles import lights_for_profile,manifest_lights,ReferenceRenderProfileError

def profile():
    return dict(engine='CYCLES',samples=16,denoising=False,view_transform='Standard',exposure=0,
                world_color=[.3,.3,.3,1],world_strength=.8,
                key_light=dict(type='AREA',shape='DISK',energy=40,size_m=2,
                               T_world_from_light=[[1,0,0,0],[0,1,0,0],[0,0,1,4],[0,0,0,1]]))

def test_key_light_and_list_profiles_are_equivalent_without_manifest_mutation():
    single=profile();listed=copy.deepcopy(single);listed['lights']=[listed.pop('key_light')]
    before=copy.deepcopy(single)
    assert lights_for_profile(single)==lights_for_profile(listed)
    manifest=dict(cameras=[dict(render_profile='cycles_v2')],render_profiles={'cycles_v2':single})
    assert manifest_lights(manifest)=={'cycles_v2':[single['key_light']]}
    assert single==before and 'lights' not in single

def test_missing_lighting_is_reference_error_not_silent_unlit_fallback():
    p=profile();p.pop('key_light')
    with pytest.raises(ReferenceRenderProfileError):lights_for_profile(p)
    with pytest.raises(ReferenceRenderProfileError):manifest_lights(dict(cameras=[dict(render_profile='missing')],render_profiles={}))

def test_explicit_empty_light_list_is_valid_world_only_lighting():
    p=profile();p.pop('key_light');p['lights']=[]
    assert lights_for_profile(p)==[]
