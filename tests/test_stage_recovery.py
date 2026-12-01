"""Failure injection for persistent bounds, scoring-only skips and API budgets."""
from pathlib import Path
import pytest
from three_d_rsi.rsi.stage_recovery import scoring, ScoringSkipped
from three_d_rsi.rsi.store import atomic, read
from three_d_rsi.rsi.official_agent import OfficialAgentAdapter, AgentAttemptsExhausted


def test_scoring_exhaustion_survives_restart_without_calls(tmp_path):
    calls=[]
    def fail(*args):
        calls.append(1)
        raise RuntimeError('Retryable scoring infrastructure failure; fixture')
    args=('gt','prediction',tmp_path/'evaluation',{},'evaluator')
    for _ in range(3):
        with pytest.raises(ScoringSkipped): scoring(fail,*args,sleep=lambda _:None)
    assert len(calls)==3
    assert read(tmp_path/'scoring-recovery-evaluation/budget.json')['used']==3
    assert read(tmp_path/'scoring-recovery-evaluation/skipped.json')['model_requests']==0


def test_score_success_reuses_cached_result_and_never_repeats_model(tmp_path):
    calls=[]
    def score(*args):
        calls.append(1)
        if len(calls)<3: raise TimeoutError('local fixture')
        return {'status':'computed','metrics':{}}
    args=('gt','prediction',tmp_path/'evaluation',{},'evaluator')
    expected=scoring(score,*args,sleep=lambda _:None)
    assert scoring(score,*args,sleep=lambda _:None)==expected
    assert len(calls)==3


def test_scoring_identity_error_is_not_swallowed_or_retried(tmp_path):
    calls=[]
    def bad(*args):
        calls.append(1);raise ValueError('GT changed')
    with pytest.raises(ValueError,match='GT changed'):
        scoring(bad,'gt','prediction',tmp_path/'evaluation',{},'evaluator',sleep=lambda _:None)
    assert len(calls)==1


def test_existing_local_failures_are_not_reset(tmp_path):
    out=tmp_path/'evaluation';out.mkdir()
    atomic(out/'retryable.json',{'retryable':True})
    archive=tmp_path/'evaluation.attempts';archive.mkdir()
    (archive/'one').mkdir();(archive/'two').mkdir()
    def no_call(*args): raise AssertionError('exhausted legacy stage was called again')
    with pytest.raises(ScoringSkipped):
        scoring(no_call,'gt','prediction',out,{},'evaluator',sleep=lambda _:None)


def test_interrupted_reservation_is_counted_on_resume(tmp_path):
    calls=[]
    def interrupted(*args):
        calls.append(1);raise KeyboardInterrupt('allocation lost')
    args=('gt','prediction',tmp_path/'evaluation',{},'evaluator')
    with pytest.raises(KeyboardInterrupt): scoring(interrupted,*args,sleep=lambda _:None)
    def fail(*args):
        calls.append(1);raise TimeoutError('fixture')
    with pytest.raises(ScoringSkipped): scoring(fail,*args,sleep=lambda _:None)
    assert len(calls)==3


@pytest.mark.parametrize('rsi,maximum',[(True,6),(False,1)])
def test_native_session_budget_shared_across_restart_and_format_directories(tmp_path,rsi,maximum):
    adapter=OfficialAgentAdapter.__new__(OfficialAgentAdapter)
    adapter.stop_requested=False;adapter.model='fixture-model';adapter.harness_identity={'fixture':True}
    adapter.rsi=rsi;adapter._cost=lambda _:None
    calls=[]
    def fail(*args):
        calls.append(1);raise RuntimeError('any upstream failure type')
    adapter._session=fail
    root=tmp_path/'request'
    for folder in [root,root,root/'retries/01',root/'retries/02',root]:
        with pytest.raises(AgentAttemptsExhausted): adapter.call('plan',{'instruction':'fixture'},folder)
    assert len(calls)==maximum
    assert read(root/'agent_session_budget.json')['used']==maximum
