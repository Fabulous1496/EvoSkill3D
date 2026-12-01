import json
from pathlib import Path
from three_d_rsi.rsi import runtime

def test_completed_partial_is_reused_without_scoring(monkeypatch,tmp_path):
    out=tmp_path/'evaluation';out.mkdir();score={'status':'partial','protocol':'numeric-seven-1.3'}
    (out/'scores.json').write_text(json.dumps(score))
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**k: (_ for _ in ()).throw(AssertionError('must reuse cached score')))
    assert runtime.score_submission('gt','pred',out,{},'config')==score

def test_interrupted_or_infrastructure_failed_scoring_is_archived_and_retried(monkeypatch,tmp_path):
    for cached in [False,True]:
        parent=tmp_path/str(cached);parent.mkdir();out=parent/'evaluation';out.mkdir()
        (out/'evidence.txt').write_text('keep interrupted evidence')
        if cached:(out/'scores.json').write_text(json.dumps({'status':'evaluator_error'}))
        (parent/'scorer.log').write_text('old log');(parent/'scorer_receipt.json').write_text('{}')
        calls=[]
        class Child:
            pid=999999999
            def wait(self,timeout):return 0
        def launch(command,**kwargs):
            calls.append(command);assert kwargs['pass_fds']
            target=Path(command[command.index('--out')+1]);target.mkdir()
            (target/'scores.json').write_text(json.dumps({'status':'partial'}))
            return Child()
        monkeypatch.setattr(runtime.subprocess,'Popen',launch)
        config=dict(device='cpu',with_curvature=True,semantics=[],evaluator_timeout_seconds=10)
        assert runtime.score_submission('gt','prediction.blend',out,config,'frozen.json')['status']=='partial'
        assert len(calls)==1
        archived=list((parent/'evaluation.attempts').glob('*/evaluation/evidence.txt'))
        assert len(archived)==1 and archived[0].read_text()=='keep interrupted evidence'
        assert runtime.score_submission('gt','prediction.blend',out,config,'frozen.json')['status']=='partial'
        assert len(calls)==1

def test_live_scorer_lock_rejects_duplicate_submission(monkeypatch,tmp_path):
    import fcntl,pytest
    out=tmp_path/'evaluation'
    with (tmp_path/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**k:pytest.fail('duplicate scorer'))
        with pytest.raises(BlockingIOError):runtime.score_submission('gt','pred',out,{},'config')
