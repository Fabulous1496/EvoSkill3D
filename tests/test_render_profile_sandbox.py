"""Render both recorded lighting schemas through the real isolated worker."""
import copy,json
from pathlib import Path
import numpy as np
import pytest
from three_d_rsi.agent.sandbox import run
from three_d_rsi.evaluation_sandbox import extract_prediction
pytestmark=pytest.mark.sandbox

def test_key_light_and_lights_render_identically(tmp_path):
    public=tmp_path/'public';public.mkdir();code=tmp_path/'code.py'
    code.write_text('import bpy\nbpy.ops.mesh.primitive_cube_add()\n')
    assert run(code,public,tmp_path/'output',timeout=30)['status']=='complete'
    pose=np.eye(4);pose[2,3]=5
    profile=dict(engine='CYCLES',samples=2,denoising=False,view_transform='Standard',exposure=0,
        world_color=[.3,.3,.3,1],world_strength=.8,key_light=dict(type='AREA',shape='DISK',energy=100,size_m=2,T_world_from_light=pose.tolist()))
    m=dict(render_profiles={'test':profile},cameras=[dict(camera_id='test',image='reference.png',resolution=[64,64],
        projection='ORTHO',T_world_from_camera=pose.tolist(),near_m=.01,far_m=100,ortho_scale_m=3,
        camera_to_pixel=[[64/3,0,0,32],[0,-64/3,0,32]],render_profile='test')])
    images=[]
    for kind in ['key','list']:
        value=copy.deepcopy(m)
        if kind=='list':value['render_profiles']['test']['lights']=[value['render_profiles']['test'].pop('key_light')]
        path=tmp_path/(kind+'.json');path.write_text(json.dumps(value))
        out=tmp_path/kind
        receipt=extract_prediction(tmp_path/'output/prediction.blend',out,timeout=90,cameras=path,align_center_m=[0,0,0])
        assert receipt['status']=='computed',(out/'extraction.log').read_text()
        assert json.loads((out/'renders/cameras.json').read_text())['render_profiles']==value['render_profiles']
        from PIL import Image
        images.append(np.asarray(Image.open(out/'renders/view_000.png')))
    assert np.array_equal(images[0],images[1])
