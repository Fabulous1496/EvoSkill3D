"""Real Linux isolation checks; run under Slurm with the existing bpy environment."""
import json
import pytest
pytestmark = pytest.mark.sandbox
from pathlib import Path

from three_d_rsi.rsi.analysis_sandbox import analyze
from three_d_rsi.agent.sandbox import run
from three_d_rsi.evaluation_sandbox import extract_prediction


def test_analysis_cannot_access_host_credentials_network_or_modify_inputs(tmp_path, monkeypatch):
    sentinel = tmp_path / 'private_gt'
    sentinel.write_text('GT_SENTINEL')
    monkeypatch.setenv('OPENAI_API_KEY', 'SECRET_SENTINEL')
    code = '''import json, pathlib, socket, os
assert 'OPENAI_API_KEY' not in os.environ
assert not pathlib.Path(%r).exists()
assert json.loads(pathlib.Path('/input/experiences.json').read_text()) == {'safe': 'training'}
try:
    pathlib.Path('/input/experiences.json').write_text('changed')
except OSError:
    pass
else:
    raise AssertionError('Input writable')
try:
    socket.create_connection(('1.1.1.1', 80), .2)
except OSError:
    pass
else:
    raise AssertionError('Network accessible')
pathlib.Path('/work/result.json').write_text(json.dumps({'isolated': True}))
''' % str(sentinel)
    result = analyze(code, {'safe': 'training'}, tmp_path / 'analysis')
    assert result['receipt']['status'] == 'complete', (tmp_path / 'analysis/analysis.log').read_text()
    assert result['result'] == {'isolated': True}
    assert sentinel.read_text() == 'GT_SENTINEL'


def test_analysis_timeout_and_symlink_output(tmp_path):
    result = analyze('import time; time.sleep(20)', {}, tmp_path / 'timeout', timeout=2)
    assert result['receipt']['status'] == 'analysis_timeout'
    result = analyze("import os; os.symlink('/input/experiences.json','/work/result.json')", {}, tmp_path / 'symlink')
    assert result['receipt']['status'] == 'invalid_analysis_output'


def test_actor_submission_is_independently_extracted_without_autoexec(tmp_path):
    public = tmp_path / 'public'
    public.mkdir()
    code = tmp_path / 'code.py'
    code.write_text('''import bpy
bpy.ops.mesh.primitive_cube_add()
text = bpy.data.texts.new('malicious.py')
text.write("print('AUTOEXEC_RAN', flush=True); import bpy; bpy.ops.mesh.primitive_uv_sphere_add()")
text.use_module = True
''')
    execution = run(code, public, tmp_path / 'output', timeout=30)
    assert execution['status'] == 'complete', (tmp_path / 'execution.log').read_text()
    result = extract_prediction(tmp_path / 'output/prediction.blend', tmp_path / 'extracted', timeout=30)
    assert result['status'] == 'computed'
    assert result['gt_mounted'] is False
    assert not (tmp_path / 'extracted/AUTOEXEC_RAN').exists()
    assert 'AUTOEXEC_RAN' not in (tmp_path / 'extracted/extraction.log').read_text()
    assert json.loads((tmp_path / 'extracted/prediction_metadata.json').read_text())['triangles'] == 12

def test_shared_library_primitives_execute_in_actor_sandbox(tmp_path):
    from three_d_rsi.rsi.registry import seed_bundle,retrieve
    from three_d_rsi.rsi.runtime import materialize_context
    public=tmp_path/'public';public.mkdir()
    context=retrieve(seed_bundle(),['box dimensions'])
    materialize_context(public,context)
    code=tmp_path/'actor.py';code.write_text("import sys\nsys.path.insert(0,'/input/skills')\nfrom basic_scene import reset_scene\nfrom basic_material import principled_material\nfrom basic_primitives import box\nreset_scene()\nbox('example',(0,0,0),(1,2,3),principled_material('gray',(.4,.4,.4)))\n")
    result=run(code,public,tmp_path/'output',timeout=30);assert result['status']=='complete'
    receipt=extract_prediction(tmp_path/'output/prediction.blend',tmp_path/'extracted',timeout=30)
    assert receipt['status']=='computed'
    import numpy as np
    with np.load(tmp_path/'extracted/prediction_mesh.npz') as z:assert np.allclose(np.ptp(z['vertices'],axis=0),[1,2,3])

def test_two_region_prediction_previews_are_bounded_and_cached(tmp_path):
    from three_d_rsi.rsi.previews import render_previews
    from PIL import Image
    import numpy as np
    public=tmp_path/'public';public.mkdir();code=tmp_path/'actor.py'
    code.write_text('import bpy\nbpy.ops.mesh.primitive_cube_add()\n')
    assert run(code,public,tmp_path/'output',timeout=30)['status']=='complete'
    location=dict(frame='gt_bbox_center_over_diagonal',center=[0,0,0],bbox_min=[-.29,-.29,-.29],bbox_max=[.29,.29,.29])
    scores={'regional_feedback':[dict(region_id=i,location=location) for i in [0,1]]}
    views=[dict(region_id=0,direction=[0,-1,0],zoom=1.),dict(region_id=0,direction=[0,0,1],zoom=1.5)]
    out=tmp_path/'inspection';first=render_previews(tmp_path/'output/prediction.blend',scores,views,12**.5,out)
    assert first['status']=='computed'
    files=list((out/'public').glob('*.png'));assert len(files)==2
    for p in files:
        a=np.asarray(Image.open(p));assert a.shape[:2]==(512,512) and a.std()>1
    stamp={p.name:p.stat().st_mtime_ns for p in files}
    assert render_previews(tmp_path/'output/prediction.blend',scores,views,12**.5,out)==first
    assert stamp=={p.name:p.stat().st_mtime_ns for p in files}
    manifest=json.loads((out/'public/cameras.json').read_text())
    assert 'T_world_from_camera' not in str(manifest) and 'diagonal_m' not in str(manifest)
    with pytest.raises(ValueError):render_previews(tmp_path/'output/prediction.blend',scores,views[:1],12**.5,out)
