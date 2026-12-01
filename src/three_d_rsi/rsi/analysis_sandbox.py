"""Execute optional Evolver analysis in the existing offline namespace boundary."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

# Internal bootstrap is invoked by absolute path with a clean environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from three_d_rsi.agent.sandbox import inside, WORKERS
from three_d_rsi.agent.resource_diagnostics import read_receipt, exit_reason
from three_d_rsi.agent.runtime_config import runtime_config, bootstrap_env
from three_d_rsi.rsi.store import write_new


def analyze(code, records, output, timeout=30):
    runtime_config()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='rsi-analysis-') as temp:
        stage = Path(temp)
        inp, work, root = [stage / x for x in ['input', 'work', 'root']]
        for folder in [inp, work, root]:
            folder.mkdir()
        # Caller provides serialized allowlisted records, never a directory mount.
        write_new(inp / 'experiences.json', records)
        script = stage / 'analysis.py'
        script.write_text(code)
        cmd = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount', '--pid',
               '--fork', '--kill-child=SIGKILL', '--net', '--ipc', '--uts',
               sys.executable, str(Path(__file__).resolve()), '--inside', str(root),
               str(script), str(inp), str(work), str(timeout)]
        with (output / 'analysis.log').open('w') as log:
            child = subprocess.Popen(cmd, env=bootstrap_env(),
                stdout=log, stderr=log, close_fds=True, start_new_session=True)
            timed_out = False
            try:
                exitcode = child.wait(timeout=timeout)
                status = 'complete' if exitcode == 0 else 'analysis_error'
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                exitcode, status = child.returncode, 'analysis_timeout'
                timed_out = True
        resources = read_receipt(work, outer_timeout=timed_out)
        reason = resources.get('termination_reason') or exit_reason(exitcode, encoded=True)
        if reason in {'cpu_limit','wall_limit'}:status = 'analysis_timeout'
        path = work / 'result.json'
        result = None
        if status == 'complete':
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024**2:
                status = 'invalid_analysis_output'
            else:
                try:
                    result = json.loads(path.read_text())
                    write_new(output / 'result.json', result)
                except (ValueError, UnicodeError):
                    status = 'invalid_analysis_output'
        receipt = dict(resources=resources, termination_reason=reason, status=status, returncode=exitcode, seconds=time.monotonic()-started,
                       backend='linux_namespaces_chroot', gt_mounted=False, network=False)
        write_new(output / 'receipt.json', receipt)
        return dict(receipt=receipt, result=result)


if __name__ == '__main__':
    if len(sys.argv) != 7 or sys.argv[1] != '--inside':
        raise SystemExit('Internal bootstrap only')
    root, code, inp, work, timeout = sys.argv[2:]
    inside(root, code, inp, work, 2, timeout,
           worker=WORKERS / 'analysis_worker.py', file_limit_mb=8)
