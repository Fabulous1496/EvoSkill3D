"""Durable local scoring retries. No path in this module can call a model."""
import errno
import fcntl
from pathlib import Path
import time

from .store import atomic, digest, read, write_new


class ScoringSkipped(RuntimeError):
    """Keep the generated submission for an independent scoring-only recovery."""


def checkpoint_adapter(adapter):
    if getattr(adapter,'stop_requested',False):
        from .campaign import PauseRequested
        raise PauseRequested('Checkpoint before another scoring-only attempt')


def retryable(exc):
    # Identity, configuration, data-integrity and programming errors stay visible.
    return (isinstance(exc, (TimeoutError, ConnectionError)) or
            isinstance(exc, OSError) and exc.errno in {errno.EIO, errno.ENOSPC, errno.ENOMEM, errno.ESTALE} or
            isinstance(exc, RuntimeError) and str(exc).startswith('Retryable scoring infrastructure failure'))


def scoring(call, gt, prediction, out, config, frozen_evaluator, *, checkpoint=lambda: None,
            maximum=3, sleep=time.sleep):
    """Reserve before execution; resume without resetting attempts or regenerating."""
    out=Path(out);out.parent.mkdir(parents=True, exist_ok=True)
    folder=out.parent/('scoring-recovery-'+out.name);folder.mkdir(exist_ok=True)
    identity=digest(dict(gt=str(gt),prediction=str(prediction),config=config,evaluator=str(frozen_evaluator)))
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner=folder/'identity.json'
        if owner.exists():
            if read(owner)!=dict(identity=identity,maximum=maximum):
                raise ValueError('Scoring recovery input/configuration changed')
        else: write_new(owner,dict(identity=identity,maximum=maximum))
        complete=folder/'complete.json'
        if complete.exists(): return read(complete)['score']
        skipped=folder/'skipped.json'
        if skipped.exists(): raise ScoringSkipped('Scoring-only recovery budget exhausted; generated code retained')
        cached=out/'scores.json';flag=out/'retryable.json'
        if cached.exists() and not (flag.exists() and read(flag).get('retryable')):
            score=read(cached)
            if score.get('status') in {'computed','fail'} and isinstance(score.get('metrics'),dict):
                write_new(complete,dict(score=score))
                return score
        budget=folder/'budget.json'
        if not budget.exists():
            # Preserve old attempts when enabling this guard on an existing state.
            archive=out.parent/(out.name+'.attempts')
            prior=len(list(archive.iterdir())) if archive.exists() else 0
            if (out/'retryable.json').exists() and read(out/'retryable.json').get('retryable'): prior+=1
            atomic(budget,dict(used=prior,maximum=maximum,adopted_prior_attempts=prior))
        while read(budget)['used']<maximum:
            checkpoint()
            used=read(budget)['used']
            if used:
                sleep(min(30,5*used));checkpoint()
            # A crash after this reservation still consumes the local attempt.
            atomic(budget,dict(used=used+1,maximum=maximum,
                              adopted_prior_attempts=read(budget).get('adopted_prior_attempts',0)))
            attempt=folder/f'{used+1:02d}.json'
            atomic(attempt,dict(status='started',unix=time.time(),model_requests=0))
            try:
                score=call(gt,prediction,out,config,frozen_evaluator)
                flag=out/'retryable.json'
                if ((flag.exists() and read(flag).get('retryable')) or
                    score.get('status') in {'evaluator_error','verifier_error','verifier_timeout'}):
                    raise RuntimeError('Retryable scoring infrastructure failure; retained submission')
            except Exception as exc:
                if not retryable(exc): raise
                atomic(attempt,dict(status='failed',error_type=type(exc).__name__,
                                    unix=time.time(),model_requests=0))
                continue
            atomic(attempt,dict(status='completed',unix=time.time(),model_requests=0))
            write_new(complete,dict(score=score))
            return score
        write_new(skipped,dict(status='infrastructure_skipped',stage='scoring',
                              attempts=read(budget)['used'],model_requests=0,
                              code_retained=True,needs_scoring_only_recovery=True))
        raise ScoringSkipped('Scoring-only recovery budget exhausted; generated code retained')
