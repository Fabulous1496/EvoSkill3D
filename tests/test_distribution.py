"""Distribution contracts and evaluator/model input separation."""
import ast,json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from evoskill3d.common import PROJECT
from evoskill3d.data import load_tasks, model_input
from evoskill3d.export_cli import export
from evoskill3d.release_cli import evaluate_mesh


def test_model_input_whitelist(tmp_path):
    public=tmp_path/'task/public';public.mkdir(parents=True)
    Image.new('RGB',(8,8)).save(public/'view.png')
    (public/'cameras.json').write_text(json.dumps({'cameras':[{'camera_id':'c0','image':'view.png','resolution':[8,8],'entity_count':42,'internal_note':'hidden'}], 'entities':[42]}))
    record=dict(instruction='Reconstruct from views',images=['task/public/view.png'],cameras='task/public/cameras.json',category='s5',family='private',gt_json='task/private/gt.json')
    inputs=model_input(tmp_path,record)
    assert set(inputs)=={'instruction','images','cameras'}
    assert set(inputs['cameras']['cameras'][0])=={'camera_id','image','resolution'}
    assert 'private' not in str(inputs)
    index=tmp_path/'metadata/all';index.mkdir(parents=True)
    (index/'test.jsonl').write_text(json.dumps(record)+'\n')
    assert load_tasks(tmp_path)==[record]
    assert load_tasks(tmp_path,'hardset','train')==[]
    with pytest.raises(ValueError):load_tasks(tmp_path,'unknown')


def test_export_passes_center_and_public_cameras_not_private_mesh(tmp_path,monkeypatch):
    public=tmp_path/'task/public';public.mkdir(parents=True)
    (public/'cameras.json').write_text('{}')
    gt=tmp_path/'task/private';gt.mkdir()
    np.savez(gt/'gt.npz',vertices_m=np.array([[0.,1.,2.],[2.,3.,4.]]))
    submission=tmp_path/'submission.blend';submission.write_bytes(b'trusted fixture')
    calls=[]
    monkeypatch.setattr('evoskill3d.export_cli.subprocess.run',lambda command,**kw:calls.append((command,kw)))
    export(gt,submission,tmp_path/'export','blender-test')
    command,kw=calls[0]
    assert command[0]=='blender-test' and kw=={'check':True}
    assert command[-3:]==['1.0','2.0','3.0']
    assert str(gt/'gt.npz') not in command and str(gt) not in command
    assert str(public/'cameras.json') in command
    assert Path(command[command.index('--python')+1]).is_file()
    with pytest.raises(ValueError):export(gt,submission,gt/'output')


def test_frozen_configs_match_checkout():
    root=Path(__file__).resolve().parents[1]
    for p in (root/'configs').glob('*.json'):
        assert p.read_bytes()==(root/'src/evoskill3d/configs'/p.name).read_bytes()


def test_no_unavailable_internal_imports():
    root=Path(__file__).resolve().parents[1]/'src'
    for p in root.rglob('*.py'):
        tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('evoskill3d.'):
                module=root.joinpath(*node.module.split('.'))
                assert module.with_suffix('.py').exists() or (module/'__init__.py').exists(),(p,node.module)


def test_weight_downloader_help_does_not_import_download_backend(monkeypatch,capsys):
    import sys
    from evoskill3d.download_weights import main
    monkeypatch.setitem(sys.modules,'huggingface_hub',None)
    monkeypatch.setattr(sys,'argv',['evoskill3d-download-weights','--help'])
    with pytest.raises(SystemExit) as exc:main()
    assert exc.value.code==0
    assert 'Download the pinned semantic models' in capsys.readouterr().out
