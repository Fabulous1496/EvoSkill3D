"""Read a saved blend in a fresh, bounded namespace; no generated Python is run."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from three_d_rsi.agent.runtime_config import bootstrap_env, runtime_config
from three_d_rsi.agent.resource_diagnostics import budgets, read_receipt
from three_d_rsi.common import sha

VALIDATION_SECONDS = 120

def validate_prediction(source, output, *, memory_gb=32, timeout=VALIDATION_SECONDS):
    runtime_config()
    timeout, _ = budgets(timeout)
    source, output = Path(source), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    if source.is_symlink() or not source.is_file():
        raise ValueError('Prediction must be a regular standalone file')
    size = source.stat().st_size
    digest = sha(source)
    with tempfile.TemporaryDirectory(prefix='.validate-', dir=output) as temp:
        stage = Path(temp)
        inp, work, root = [stage/x for x in ('input', 'work', 'root')]
        for p in (inp, work, root):p.mkdir()
        shutil.copyfile(source, inp/'submission.blend')
        if sha(inp/'submission.blend') != digest or sha(source) != digest:
            raise ValueError('Prediction changed during validation snapshot')
        command = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--pid',
                   '--fork', '--kill-child=SIGKILL', '--net', '--ipc', '--uts',
                   sys.executable, str(Path(__file__).resolve()), '--inside',
                   str(root), str(inp), str(work), str(memory_gb), str(timeout)]
        timed_out = False
        with (output/'validation.log').open('w') as log:
            child = subprocess.Popen(command, env=bootstrap_env(), stdout=log, stderr=log,
                                     close_fds=True, start_new_session=True)
            try:code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL);child.wait()
                code = child.returncode;timed_out = True
        resources = read_receipt(work, outer_timeout=timed_out)
        phase = json.loads((work/'phase.json').read_text()).get('phase') if (work/'phase.json').is_file() else None
        reason = resources.get('termination_reason')
        if code == 0 and phase == 'validated':status, reason = 'valid', 'completed'
        elif reason in {'cpu_limit', 'wall_limit'}:status = 'validation_timeout'
        elif code != 0 and phase == 'loading' and reason == 'worker_error':status, reason = 'invalid', 'unreadable_prediction'
        else:status, reason = 'validation_error', reason or 'validation_bootstrap_error'
        result = dict(status=status, termination_reason=reason, returncode=code,
                      source_sha256=digest, bytes=size, actor_file_limit_mib=128,
                      actor_file_limit_reached=size >= 128*1024**2,
                      seconds=time.monotonic()-start, cpu_timeout_seconds=timeout,
                      wall_timeout_seconds=timeout, memory_gib=memory_gb,
                      resources=resources, generated_code_executed=False,
                      autoexec=False, gt_mounted=False, network=False)
        (output/'receipt.json').write_text(json.dumps(result))
        return result

if __name__ == '__main__':
    if len(sys.argv) != 7 or sys.argv[1] != '--inside':raise SystemExit('Internal bootstrap only')
    from three_d_rsi.agent.sandbox import inside, WORKERS
    root, inp, work, memory, timeout = sys.argv[2:]
    worker = WORKERS/'validate_worker.py'
    inside(root, worker, inp, work, memory, timeout, worker=worker, file_limit_mb=8)
