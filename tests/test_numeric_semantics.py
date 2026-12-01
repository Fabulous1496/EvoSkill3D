"""Pairing rejection controls; small synthetic images are test fixtures only."""
import json
from copy import deepcopy
import pytest
from PIL import Image
from three_d_rsi.common import sha
from three_d_rsi.numeric_semantics import validate_pairs

@pytest.mark.parametrize('mutation',['none','missing','camera','profile','hash','resolution'])
def test_frozen_pairs(tmp_path,mutation):
    g=tmp_path/'g';p=tmp_path/'p';g.mkdir();p.mkdir()
    for root in [g,p]:Image.new('RGB',(8,8)).save(root/'view.png')
    reference=dict(render_profiles={'fixed':{'samples':16}},cameras=[dict(camera_id='a',resolution=[8,8],image='view.png',sha256=sha(g/'view.png'),projection='ORTHO')])
    prediction=deepcopy(reference)
    if mutation=='missing':prediction['cameras']=[]
    if mutation=='camera':prediction['cameras'][0]['camera_id']='b'
    if mutation=='profile':prediction['render_profiles']['fixed']['samples']=1
    if mutation=='hash':prediction['cameras'][0]['sha256']='bad'
    if mutation=='resolution':
        Image.new('RGB',(9,8)).save(p/'view.png');prediction['cameras'][0]['sha256']=sha(p/'view.png')
    (g/'cameras.json').write_text(json.dumps(reference));(p/'cameras.json').write_text(json.dumps(prediction))
    if mutation=='none':assert len(validate_pairs(g,p)[0])==1
    else:
        with pytest.raises(ValueError):validate_pairs(g,p)
