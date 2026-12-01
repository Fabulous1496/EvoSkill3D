"""Linux namespaces for official CLIs: selected inputs, tools and relay only."""
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time


def bind(root,source,target,readonly=True):
    source=Path(source);destination=root/target.lstrip('/')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if source.is_dir():destination.mkdir(exist_ok=True)
    else:destination.touch()
    subprocess.run(['/bin/mount','--bind',str(source),str(destination)],check=True)
    if readonly:subprocess.run(['/bin/mount','-o','remount,bind,ro,nosuid,nodev',str(destination)],check=True)


def inside(root, spec_path):
    spec=json.loads(Path(spec_path).read_text());root=Path(root)
    sys.path.insert(0,spec['framework_src'])
    from three_d_rsi.agent.resource_diagnostics import Usage
    receipt=open(spec['receipt_path'],'w')
    subprocess.run(['/bin/mount','--make-rprivate','/'],check=True)
    subprocess.run(['/bin/mount','-t','tmpfs','-o','size=32m,nosuid,nodev','tmpfs',str(root)],check=True)
    root.chmod(0o755)
    bind(root,'/usr','/usr')
    for name in ('bin','sbin','lib','lib64'):(root/name).symlink_to('usr/'+name)
    # Installations are selected explicitly, never mount host home/node_modules.
    bind(root,spec['binary'],'/agent/cli')
    bind(root,spec['package'],'/agent/dsh')
    for name,path in spec.get('helpers',{}).items():
        if name not in {'python','python3','python3.11','python3.12'}:bind(root,path,'/agent/'+name)
    if spec.get('companion'):
        bind(root,spec['companion'],'/agent/rg')
    for name in ('null','zero','urandom','random'):bind(root,'/dev/'+name,'/dev/'+name,False)
    for name in ('ld.so.cache','ssl/certs'):
        if (Path('/etc')/name).exists():bind(root,Path('/etc')/name,'/etc/'+name)
    # Python stdlib is sufficient for the bridge and native shell reasoning tools.
    executable=Path(sys.executable).resolve();prefix=Path(sys.base_prefix)
    bind(root,executable,'/python/bin/python')
    # Keep every shell alias on the mounted controller Python rather than the
    # host system Python, whose stdlib may have a different major/minor version.
    for name in ('python','python3','python'+f'{sys.version_info.major}.{sys.version_info.minor}'):
        if name!='python':(root/'python/bin'/name).symlink_to('python')
        (root/'agent'/name).symlink_to('/python/bin/python')
    version=f'{sys.version_info.major}.{sys.version_info.minor}'
    bind(root,prefix/('lib/python'+version),'/python/lib/python'+version)
    packages=root/('python/lib/python'+version+'/site-packages')
    if packages.exists():subprocess.run(['/bin/mount','-t','tmpfs','-o','ro,size=1m','tmpfs',str(packages)],check=True)
    for path in (prefix/'lib').glob('libpython'+version+'.so*'):bind(root,path,'/python/lib/'+path.name)
    bind(root,spec['blender_reference'],'/reference/blender-python',True)
    bind(root,spec['input'],'/input')
    bind(root,spec['work'],'/work',False)
    bind(root,spec['relay'],'/relay.sock',False)
    bind(root,spec_path,'/session.json')
    support=spec['python_tool_environment']
    bind(root,support['host_packages'],'/python-tools',True)
    bind(root,support['host_guide'],'/reference/agent-tools/README.md',True)
    bind(root,support['rg'],'/agent/rg',True)
    # Supervisor is trusted; agent process cannot see pre-chroot host descriptors.
    (root/'proc').mkdir();subprocess.run(['/bin/mount','-t','proc','-o','nosuid,nodev,noexec','proc',str(root/'proc')],check=True)
    (root/'tmp').mkdir();subprocess.run(['/bin/mount','-t','tmpfs','-o','size=1024m,nosuid,nodev','tmpfs',str(root/'tmp')],check=True)
    subprocess.run(['/bin/mount','-o','remount,bind,ro,nosuid,nodev',str(root)],check=True)
    os.chroot(root);os.chdir('/work')
    # A fresh network namespace has only loopback, which is explicitly enabled.
    import fcntl,struct
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        flags=fcntl.ioctl(s,0x8913,struct.pack('16sh',b'lo',0))
        flags=struct.unpack('16sh',flags)[1]
        fcntl.ioctl(s,0x8914,struct.pack('16sh',b'lo',flags|1))
    class Bridge(socketserver.ThreadingMixIn,socketserver.TCPServer):
        allow_reuse_address=True;daemon_threads=True
    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            import select
            with socket.socket(socket.AF_UNIX) as upstream:
                upstream.connect('/relay.sock')
                peers=(self.request,upstream)
                while True:
                    ready,_,_=select.select(peers,[],[],1200)
                    if not ready:return
                    for incoming in ready:
                        chunk=incoming.recv(65536)
                        if not chunk:return
                        outgoing=upstream if incoming is self.request else self.request
                        outgoing.sendall(chunk)
    bridge=Bridge(('127.0.0.1',18080),Forward)
    threading.Thread(target=bridge.serve_forever,daemon=True).start()
    ctypes.CDLL(None).prctl(4,0,0,0,0)  # Non-dumpable supervisor; no child ptrace.
    pid=os.fork()
    if pid==0:
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        # V8/Deno reserve large virtual address ranges. Enforce real RSS in PID1,
        # rather than an address-space limit which crashes native tool hosts.
        resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,)*2)
        resource.setrlimit(resource.RLIMIT_NOFILE,(256,)*2)
        libc=ctypes.CDLL(None,use_errno=True)
        libc.prctl(38,1,0,0,0)
        for capability in range(41):libc.prctl(24,capability,0,0,0)
        class Header(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
        class Data(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
        if libc.capset(ctypes.byref(Header(0x20080522,0)),(Data*2)()):raise OSError('capset failed')
        os.closerange(3,65536)
        env=dict(PATH='/agent:/python/bin:/usr/bin:/bin',HOME='/tmp/home',TMPDIR='/tmp',LANG='C.UTF-8',
                 LD_LIBRARY_PATH='/python/lib',NO_PROXY='*',no_proxy='*',
                 PYTHONHOME='/python',PYTHONNOUSERSITE='1',
                 DSH_HOME='/work/.dsh',DEEPSEEK_API_KEY='benchmark-relay-placeholder',
                 DSH_TELEMETRY_MODE='DISABLED',DSH_TELEMETRY_DISABLED='1',
                 NODE_OPTIONS='--max-old-space-size=4096',
                 BASH_ENV='/dev/null',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 PYTHONPATH='/python-tools',PYTHONDONTWRITEBYTECODE='1')
        for folder in ('/tmp/home','/work/.dsh'):Path(folder).mkdir()
        os.execve('/agent/cli',spec['argv'],env)
    usage=Usage();reason='completed';start=time.monotonic()
    while True:
        sample=usage.sample(Path('/proc'))
        done,status,rusage=os.wait4(pid,os.WNOHANG)
        if done:
            usage.reap(rusage);break
        if sample['rss_bytes']>spec['memory_gib']*1024**3 or sample['processes']>64 or sample['threads']>512:
            reason='native_agent_resource_limit'
            os.kill(-1,signal.SIGKILL)
            _,status,rusage=os.wait4(pid,0);usage.reap(rusage);break
        time.sleep(.05)
    receipt.write(json.dumps(dict(termination_reason=reason,wall_seconds=time.monotonic()-start,**usage.record())))
    receipt.flush();receipt.close()
    bridge.shutdown()
    # Namespace PID1 tears down every remaining subprocess on exit.
    os._exit(os.waitstatus_to_exitcode(status) if os.waitstatus_to_exitcode(status)>=0 else 128-os.waitstatus_to_exitcode(status))


if __name__=='__main__':inside(*sys.argv[1:])
