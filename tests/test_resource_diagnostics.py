import json
import signal
from pathlib import Path
import pytest
from three_d_rsi.agent.resource_diagnostics import Usage, budgets, exceeded, exit_reason, read_receipt, write_receipt

@pytest.mark.parametrize('value', [0,-1,float('inf'),float('nan'),True,'1'])
def test_invalid_budgets(value):
    with pytest.raises(ValueError):budgets(30,value)

def test_independent_limits_and_unknown_kill(tmp_path):
    assert budgets(30,3)==(30,3)
    base=dict(cpu_seconds=4,rss_bytes=10,threads=1,processes=1)
    assert exceeded(base,1,cpu_limit=3,wall_limit=30,memory_bytes=20)=='cpu_limit'
    assert exceeded(base,31,cpu_limit=30,wall_limit=30,memory_bytes=20)=='wall_limit'
    assert exceeded(base,1,cpu_limit=30,wall_limit=30,memory_bytes=5)=='memory_limit'
    assert exit_reason(-signal.SIGKILL)=='unknown_sigkill'
    assert exit_reason(-signal.SIGXCPU)=='cpu_limit'
    assert exit_reason(-signal.SIGXFSZ)=='file_size_limit'
    assert exit_reason(-signal.SIGSEGV)=='native_crash'
    write_receipt(tmp_path,dict(termination_reason='memory_limit',cpu_seconds=2))
    assert read_receipt(tmp_path,outer_timeout=True)['termination_reason']=='memory_limit'
    assert read_receipt(tmp_path,outer_timeout=True)['outer_wall_limit_reached']

def test_exited_process_cpu_is_retained_and_pid_reuse_separated(tmp_path,monkeypatch):
    monkeypatch.setattr('os.sysconf',lambda name:100)
    def process(pid,start,cpu):
        p=tmp_path/str(pid);p.mkdir(exist_ok=True)
        fields=['0']*22;fields[0]='S';fields[11]=str(cpu);fields[19]=str(start)
        (p/'stat').write_text(f'{pid} (name with spaces) '+' '.join(fields))
        (p/'status').write_text('VmRSS:\t1024 kB\nThreads:\t2\n')
        return p
    usage=Usage();p=process(2,100,200)
    assert usage.sample(tmp_path)['cpu_seconds']==2
    for f in p.iterdir():f.unlink()
    p.rmdir()
    assert usage.sample(tmp_path)['cpu_seconds']==2
    process(2,200,100)
    assert usage.sample(tmp_path)['cpu_seconds']==3
    assert usage.record()['peak_rss_bytes']==1024**2


def test_feedback_reports_cause_without_private_metadata():
    from three_d_rsi.rsi.boundaries import resource_feedback, execution_feedback
    value=dict(termination_reason='cpu_limit', failure_origin='evaluator_resource_limit',
        stage='render', path='/private/sentinel', error='sentinel',
        resources=dict(cpu_seconds=3.5, peak_rss_bytes=4096, memory_gib=float('nan'),
                       path='/private/sentinel', termination_reason='sentinel'))
    safe=resource_feedback(value)
    assert safe==dict(termination_reason='cpu_limit',failure_origin='evaluator_resource_limit',
                     stage='render',resources=dict(cpu_seconds=3.5,peak_rss_bytes=4096))
    assert 'sentinel' not in json.dumps(safe)
    assert execution_feedback(dict(status='execution_timeout',seconds=4,**value))['termination_reason']=='cpu_limit'
