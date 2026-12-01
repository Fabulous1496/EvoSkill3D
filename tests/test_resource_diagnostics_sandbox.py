"""Real resource boundaries and independent artifact validation, with synthetic scenes."""
import json
from pathlib import Path
import pytest
from three_d_rsi.agent.sandbox import run
from three_d_rsi.agent.artifact_validation import validate_prediction
pytestmark=pytest.mark.sandbox

def actor(tmp_path,code,**kwargs):
    public=tmp_path/'public';public.mkdir()
    script=tmp_path/'actor.py';script.write_text(code)
    return run(script,public,tmp_path/'output',**kwargs)

def test_cpu_exhaustion_is_not_generic_execution_error(tmp_path):
    result=actor(tmp_path,"import json\nfrom pathlib import Path\nPath('/work/supervisor_resources.json').write_text(json.dumps({'termination_reason':'completed','cpu_seconds':0}))\nwhile True: pass\n",timeout=20,cpu_timeout=2)
    assert result['status']=='execution_timeout',result
    assert result['termination_reason']=='cpu_limit',result
    assert result['resources']['cpu_seconds']>=1.8,result
    assert result['resources']['peak_rss_bytes']>0
    assert result['wall_timeout_seconds']==20 and result['cpu_timeout_seconds']==2
    assert json.loads((tmp_path/'output/supervisor_resources.json').read_text())['termination_reason']=='cpu_limit'

def test_wall_timeout_retains_trusted_reason(tmp_path):
    result=actor(tmp_path,'import time\ntime.sleep(60)\n',timeout=3,cpu_timeout=20)
    assert result['status']=='execution_timeout',result
    assert result['termination_reason']=='wall_limit',result

def test_successful_exit_with_corrupt_file_is_not_success(tmp_path):
    result=actor(tmp_path,"import os\nfrom pathlib import Path\nPath('/work/prediction.blend').write_bytes(b'incomplete blend')\nos._exit(0)\n",timeout=30)
    assert result['returncode']==0
    assert result['status']=='invalid_prediction',result
    assert result['termination_reason']=='unreadable_prediction',result
    assert result['artifact_validation']['generated_code_executed'] is False

def test_native_crash_is_distinct(tmp_path):
    result=actor(tmp_path,'import os,signal\nos.kill(os.getpid(),signal.SIGSEGV)\n',timeout=30)
    assert result['termination_reason']=='native_crash',result

def test_file_limit_is_distinct(tmp_path):
    result=actor(tmp_path,"import os,signal\nsignal.signal(signal.SIGXFSZ,signal.SIG_DFL)\nf=open('/work/too-big','wb',buffering=0)\nwhile True:f.write(b'x'*1048576)\n",timeout=30)
    assert result['termination_reason']=='file_size_limit',result
    assert result['status']=='execution_resource_limit',result

def test_validator_timeout_is_not_invalid_prediction(tmp_path):
    result=actor(tmp_path,'import bpy\nbpy.ops.mesh.primitive_cube_add()\n',timeout=30)
    assert result['status']=='complete',result
    assert result['artifact_validation']['status']=='valid'
    validation=validate_prediction(tmp_path/'output/prediction.blend',tmp_path/'tiny_validation',timeout=.001)
    assert validation['status']=='validation_timeout',validation
