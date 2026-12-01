"""Resource overrides reach each boundary without changing numerical configuration."""
import json
from pathlib import Path
import numpy as np
from three_d_rsi.rsi import runtime, scoring
from three_d_rsi.rsi.boundaries import instruction_for
from three_d_rsi.resource_budget import receipt
from test_rsi import RecordingAdapter, task, score

def test_actor_budget_and_instruction_are_frozen_per_episode(tmp_path):
    seen=[]
    def execute(code,public,output,**kwargs):
        seen.append(kwargs);output.mkdir();(output/'prediction.blend').write_bytes(b'fixture')
        return dict(status='complete',seconds=0)
    adapter=RecordingAdapter();config=dict(actor_timeout_seconds=217,sandbox_memory_gb=12)
    c=runtime.Controller(tmp_path/'state',adapter,config,executor=execute,scorer=score)
    manifest=dict(schema_version='rsi-tasks-0.1',tasks=[task(tmp_path)])
    c.run(manifest,'one')
    assert seen==[dict(timeout=217,memory_gb=12)]*3
    assert all('217 cumulative CPU seconds' in payload['instruction'] and '12 GiB memory' in payload['instruction'] for role,payload in adapter.calls if role=='actor')
    instruction=tmp_path/'state/runs/one/episode_0000/instruction.json'
    assert json.loads(instruction.read_text())['instruction']==instruction_for(c.config)
    c.run(manifest,'one');assert len(seen)==3

def test_outer_scorer_passes_budget_overrides(monkeypatch,tmp_path):
    seen={}
    class Child:
        pid=99999999
        def wait(self,timeout):seen['outer']=timeout;return 0
    def launch(command,**kwargs):
        seen['command']=command
        out=Path(command[command.index('--out')+1]);out.mkdir()
        (out/'scores.json').write_text(json.dumps(dict(status='computed')))
        return Child()
    monkeypatch.setattr(runtime.subprocess,'Popen',launch)
    config=dict(device='cpu',semantics=[],with_curvature=True,evaluator_timeout_seconds=31000,geometry_timeout_seconds=2000,render_timeout_seconds=20000,sandbox_memory_gb=48)
    runtime.score_submission('gt','pred',tmp_path/'eval',config,'frozen')
    for flag,value in [('--geometry-timeout','2000'),('--render-timeout','20000'),('--sandbox-memory-gb','48')]:
        assert seen['command'][seen['command'].index(flag)+1]==value
    assert seen['outer']==31000

def test_extraction_uses_geometry_and_render_budgets(monkeypatch,tmp_path):
    frozen=tmp_path/'config.json';frozen.write_text(json.dumps(scoring.default_config({'schema_version':'rsi-gt-1.1'})))
    metadata={'schema_version':'rsi-gt-1.1'}
    arrays={'vertices_m':np.array([[0.,0.,0.],[1.,1.,1.]]),'sharp_edges':np.ones((1,2)), 'curvature_valid':np.ones(1,dtype=bool)}
    monkeypatch.setattr(scoring,'load',lambda p:(metadata,arrays))
    monkeypatch.setattr(scoring,'default_config',lambda g:json.loads(frozen.read_text()))
    calls=[]
    monkeypatch.setattr(scoring,'extract_prediction',lambda *a,**k:(calls.append(k) or dict(status='extraction_timeout')))
    for i,semantics in enumerate([[],['dinov2']]):
        scoring.score(tmp_path/'task/private',tmp_path/'model.blend',tmp_path/f'out{i}',frozen,semantics,'cpu',geometry_timeout=2000,render_timeout=20000,memory_gb=48)
    assert [c['timeout'] for c in calls]==[2000,20000]
    assert all(c['memory_gb']==48 for c in calls)
    assert json.loads((tmp_path/'out1/resource_budget.json').read_text())['render_cpu_and_wall_seconds']==20000
