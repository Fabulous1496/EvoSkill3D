"""Read recorded lighting schemas without changing the reference manifest."""
import math

class ReferenceRenderProfileError(ValueError):
    """Invalid reference configuration, not an invalid model submission."""

def lights_for_profile(profile):
    required={'engine','samples','denoising','view_transform','exposure','world_color','world_strength'}
    if not isinstance(profile,dict) or not required <= profile.keys():
        raise ReferenceRenderProfileError('Reference render profile is missing required settings')
    if profile['engine']!='CYCLES':
        raise ReferenceRenderProfileError('Unsupported reference render engine')
    if 'lights' in profile:
        lights=profile['lights']
    elif 'key_light' in profile:
        lights=[profile['key_light']]
    else:
        raise ReferenceRenderProfileError('Reference render profile requires lights or key_light')
    if not isinstance(lights,list):raise ReferenceRenderProfileError('Reference lights must be a list')
    for light in lights:
        if not isinstance(light,dict) or not {'type','energy','T_world_from_light'} <= light.keys():
            raise ReferenceRenderProfileError('Incomplete reference light')
        if light['type']=='AREA' and not {'shape','size_m'} <= light.keys():
            raise ReferenceRenderProfileError('Incomplete reference area light')
        matrix=light['T_world_from_light']
        try:valid=len(matrix)==4 and all(len(row)==4 and all(math.isfinite(float(x)) for x in row) for row in matrix)
        except (TypeError,ValueError):valid=False
        if not valid:raise ReferenceRenderProfileError('Invalid reference light transform')
    return lights

def manifest_lights(manifest):
    try:
        names={camera['render_profile'] for camera in manifest['cameras']}
        return {name:lights_for_profile(manifest['render_profiles'][name]) for name in names}
    except (KeyError,TypeError) as exc:
        raise ReferenceRenderProfileError('Missing reference camera/render profile mapping') from exc
