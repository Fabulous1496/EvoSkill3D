"""Untrusted bpy execution in fresh Linux user/mount/PID/network namespaces.

The controller keeps API credentials and private GT outside this filesystem.
No unsandboxed fallback is permitted. Requires unprivileged user namespaces.
"""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from three_d_rsi.agent.runtime_config import runtime_config, bootstrap_env
from three_d_rsi.common import PROJECT
from three_d_rsi.agent.resource_diagnostics import Usage, budgets, exceeded, exit_reason, read_receipt, write_receipt
from three_d_rsi.resource_budget import ACTOR_SECONDS, MEMORY_GIB
WORKERS = Path(__file__).resolve().parents[1] / 'workers'


def clean_env():
    return dict(PATH='/usr/bin:/bin', HOME='/tmp', TMPDIR='/tmp',
                LANG='C.UTF-8', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1', MALLOC_ARENA_MAX='2',
                LD_LIBRARY_PATH='/python/lib:/runtime-lib',
                BLENDER_USER_CONFIG='/tmp/blender/config',
                BLENDER_USER_SCRIPTS='/tmp/blender/scripts',
                BLENDER_USER_EXTENSIONS='/tmp/blender/extensions')


def run(code, public, output, timeout=ACTOR_SECONDS, memory_gb=MEMORY_GIB, *, cpu_timeout=None):
    """Run one code file; output is the only persistent writable host mount."""
    timeout, cpu_timeout = budgets(timeout, cpu_timeout)
    runtime_config()  # Fail before executing code if deployment is incomplete.
    code, public, output = [Path(p).resolve() for p in (code, public, output)]
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh actor output directory')
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='rsi-sandbox-') as temporary:
        command = ['/usr/bin/unshare', '--user', '--map-root-user', '--mount',
                   '--pid', '--fork', '--kill-child=SIGKILL', '--net', '--ipc', '--uts',
                   sys.executable, str(Path(__file__).resolve()), '--inside', temporary,
                   str(code), str(public), str(output), str(memory_gb), str(timeout), str(cpu_timeout)]
        # Do not pass the controller's credentials, proxy, PYTHONPATH or home.
        env = bootstrap_env()
        with (output.parent/'.execution.lock').open('a') as lock, (output.parent/'execution.log').open('w') as log:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            child = subprocess.Popen(command, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     close_fds=True, pass_fds=(lock.fileno(),))
            timed_out = False
            try:
                returncode = child.wait(timeout=timeout)
                status = 'complete' if returncode == 0 else 'execution_error'
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                returncode, status = child.returncode, 'execution_timeout'
                timed_out = True
    execution_seconds = time.monotonic()-start
    diagnostics = read_receipt(output, outer_timeout=timed_out)
    reason = diagnostics.get('termination_reason') or exit_reason(returncode, encoded=True)
    if reason in {'cpu_limit', 'wall_limit'}:status = 'execution_timeout'
    elif status != 'complete' and reason in {'memory_limit','process_limit','thread_limit','file_size_limit'}:status = 'execution_resource_limit'
    prediction = output/'prediction.blend'
    validation = None
    if status == 'complete':
        if prediction.is_symlink() or not prediction.is_file():
            status, reason = 'missing_prediction', 'missing_prediction'
        else:
            from three_d_rsi.agent.artifact_validation import validate_prediction
            validation = validate_prediction(prediction, output/'artifact_validation', memory_gb=memory_gb)
            if validation['status'] != 'valid':
                status = {'validation_timeout':'prediction_validation_timeout', 'validation_error':'prediction_validation_error'}.get(validation['status'], 'invalid_prediction')
                reason = validation['termination_reason']
    return dict(status=status, returncode=returncode, termination_reason=reason,
                failure_origin='validation_infrastructure' if status.startswith('prediction_validation_') else 'actor' if status!='complete' else None,
                resources=diagnostics, artifact_validation=validation,
                execution_seconds=execution_seconds, seconds=time.monotonic()-start,
                timeout_seconds=timeout, memory_gb=memory_gb,
                cpu_timeout_seconds=cpu_timeout, wall_timeout_seconds=timeout,
                backend='linux_namespaces_chroot')


def inside(root, code, public, output, memory_gb, timeout, worker=None, file_limit_mb=128, cpu_timeout=None):
    timeout, cpu_timeout = budgets(float(timeout), None if cpu_timeout is None else float(cpu_timeout))
    root = Path(root)
    def command(*args):
        subprocess.run(args, check=True, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL)
    command('/bin/mount', '--make-rprivate', '/')
    command('/bin/mount', '-t', 'tmpfs', '-o', 'size=32m,nosuid,nodev', 'tmpfs', str(root))
    def bind(source, destination, readonly=True):
        source, target = Path(source), root/destination.lstrip('/')
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            target.mkdir(exist_ok=True)
        else:
            target.touch()
        command('/bin/mount', '--bind', str(source), str(target))
        if readonly:
            command('/bin/mount', '-o', 'remount,bind,ro,nosuid,nodev', str(target))
    # System libraries only; host home, workspace and process tree stay outside.
    bind('/usr', '/usr')
    for name in ['bin', 'sbin', 'lib', 'lib64']:
        (root/name).symlink_to('usr/'+name)
    deployment = runtime_config()
    python_root = Path(deployment['python_home'])
    version = deployment['python_version']
    bind(deployment['python_executable'], '/python/bin/python')
    bind(python_root / ('lib/python' + version), '/python/lib/python' + version)
    # Hide Anaconda's unrelated site packages (and any startup hooks).
    command('/bin/mount', '-t', 'tmpfs', '-o', 'ro,size=1m,nosuid,nodev',
            'tmpfs', str(root / ('python/lib/python' + version + '/site-packages')))
    for library in (python_root/'lib').glob('libpython' + version + '.so*'):
        bind(library, '/python/lib/'+library.name)
    bind(deployment['packages'], '/runtime')
    if deployment.get('library_dir'):
        bind(deployment['library_dir'], '/runtime-lib')
    else:
        (root/'runtime-lib').mkdir()
    for name in ['ld.so.cache', 'fonts']:
        if (Path('/etc')/name).exists():
            bind(Path('/etc')/name, '/etc/'+name)
    for name in ['null', 'zero', 'urandom', 'random']:
        bind('/dev/'+name, '/dev/'+name, readonly=False)
    bind(public, '/input')
    bind(code, '/code.py')
    bind(worker or WORKERS/'worker.py', '/worker.py')
    # The generated program never receives a writable host directory. Its output
    # is a quota-limited tmpfs, copied by the trusted namespace supervisor later.
    (root/'work').mkdir()
    work_mb = 16 if file_limit_mb == 8 else 4096 if file_limit_mb == 2048 else 256
    command('/bin/mount', '-t', 'tmpfs', '-o', f'size={work_mb}m,nr_inodes=1024,nosuid,nodev,noexec', 'tmpfs', str(root/'work'))
    (root/'proc').mkdir()
    command('/bin/mount', '-t', 'proc', '-o', 'nosuid,nodev,noexec', 'proc', str(root/'proc'))
    (root/'tmp').mkdir()
    command('/bin/mount', '-t', 'tmpfs', '-o', 'size=512m,nr_inodes=4096,nosuid,nodev', 'tmpfs', str(root/'tmp'))
    command('/bin/mount', '-o', 'remount,bind,ro,nosuid,nodev', str(root))
    supervisor(root, Path(output), int(memory_gb), timeout, cpu_timeout, file_limit_mb)
    os.chdir(root)
    os.chroot('.')
    os.chdir('/work')
    resource.setrlimit(resource.RLIMIT_AS, (int(memory_gb)*1024**3,)*2)
    # SIGXCPU distinguishes CPU exhaustion; supervisor remains authoritative if ignored.
    import math
    resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(cpu_timeout), math.ceil(cpu_timeout)+1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (int(file_limit_mb)*1024**2,)*2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256,)*2)
    resource.setrlimit(resource.RLIMIT_NPROC, (512,)*2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS')
    for capability in range(41):
        libc.prctl(24, capability, 0, 0, 0)  # PR_CAPBSET_DROP
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
    class Data(ctypes.Structure):
        _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32),
                    ('inheritable', ctypes.c_uint32)]
    if libc.capset(ctypes.byref(Header(0x20080522, 0)), (Data*2)()):
        raise OSError(ctypes.get_errno(), 'capset')
    os.closerange(3, 65536)  # No inherited host descriptors in generated code.
    os.execve('/python/bin/python', ['/python/bin/python', '-I', '/worker.py'], clean_env())


def supervisor(root, output, memory_gb, timeout, cpu_timeout, file_limit_mb):
    """PID 1 writes trusted accounting outside the worker's chroot and allowlist."""
    if os.getpid() != 1:raise RuntimeError('Expected a fresh PID namespace')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0):raise OSError(ctypes.get_errno(), 'PR_SET_DUMPABLE')
    child = os.fork()
    if child == 0:return
    start = time.monotonic()
    usage = Usage()
    reason = None
    status = None
    last_write = 0
    def persist(final=False):
        write_receipt(output, dict(schema='sandbox-resources-1', available=True, final=final,
            termination_reason=reason, wall_seconds=time.monotonic()-start,
            limits=dict(cpu_seconds=cpu_timeout, wall_seconds=timeout, memory_gib=memory_gb,
                        single_file_mib=file_limit_mb, processes=64, threads=512), **usage.record()))
    try:
        persist()
        while True:
            sample = usage.sample(root/'proc')
            pid, status, child_usage = os.wait4(child, os.WNOHANG)
            if pid:
                usage.reap(child_usage)
                reason = exit_reason(os.waitstatus_to_exitcode(status))
                break
            reason = exceeded(sample, time.monotonic()-start, cpu_limit=cpu_timeout,
                              wall_limit=timeout, memory_bytes=memory_gb*1024**3)
            if reason:
                persist()
                os.kill(-1, signal.SIGKILL)
                _, status, child_usage = os.wait4(child, 0)
                usage.reap(child_usage)
                break
            if time.monotonic()-last_write >= 1:
                persist();last_write=time.monotonic()
            time.sleep(.05)
    finally:
        try:os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:pass
        while True:
            try:os.waitpid(-1,0)
            except ChildProcessError:break
        persist(final=True)
    code = os.waitstatus_to_exitcode(status)
    output.mkdir(parents=True, exist_ok=True)
    allowed = ['prediction.blend','result.json','phase.json','prediction_mesh.npz','prediction_metadata.json',
               'renders/cameras.json'] + [f'renders/view_{i:03d}.png' for i in range(64)]
    for name in allowed:
        path = root/'work'/name
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root):
            continue
        try:
            if not stat.S_ISREG(path.stat().st_mode):continue
        except FileNotFoundError:
            continue
        target = output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    os._exit(code if code >= 0 else 128-code)


if __name__ == '__main__':
    if len(sys.argv) not in (8, 9) or sys.argv[1] != '--inside':
        raise SystemExit('Internal namespace bootstrap; use sandbox.run().')
    inside(*sys.argv[2:8], cpu_timeout=sys.argv[8] if len(sys.argv)==9 else None)
