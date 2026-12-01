"""Explicit read-only tool/reference mounts; secrets never enter the namespace."""
import boot
import hashlib
import json
from pathlib import Path
import subprocess
from three_d_rsi.rsi.store import digest, write_new


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    cfg=boot.RUNTIME
    for key in ('python_tools','tools_guide','rg','blender_reference','harness_package','node','runtime_config'):
        if not Path(cfg[key]).is_absolute() or not Path(cfg[key]).exists():
            raise ValueError('Missing absolute runtime path: '+key)
    packages=Path(cfg['python_tools'])
    if not all((packages/name).is_dir() for name in ('PIL','numpy','scipy','cv2','skimage','trimesh','shapely')):
        raise ValueError('Preinstall the required Python image and geometry tools')
    files={str(p.relative_to(packages)):sha(p) for p in sorted(packages.rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    package=Path(cfg['harness_package'])
    version=json.loads((package/'node_modules/@deepseek-ai/dsh/package.json').read_text())['version']
    if version!='0.2.2-rc.1': raise ValueError('Use the pinned official dsh version 0.2.2-rc.1')
    if subprocess.check_output([cfg['node'],'--version'],text=True).strip()!='v24.22.2':
        raise ValueError('Use the pinned Node 24.22.2 binary')
    harness={str(p.relative_to(package)):sha(p) for p in sorted(package.rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts}
    return dict(packages_sha256=digest(files),guide_sha256=sha(cfg['tools_guide']),
        rg_sha256=sha(cfg['rg']),node_sha256=sha(cfg['node']),
        harness_sha256=digest(harness),harness_version=version,
        runtime_config_sha256=sha(cfg['runtime_config']))


class NamespaceProcesses:
    def __init__(self,epoch): self.epoch=epoch
    def __getattr__(self,name): return getattr(subprocess,name)
    def Popen(self,args,*positional,**kwargs):
        args=list(args)
        if str(boot.HERE/'namespace.py') in args:
            path=Path(args[-1]);spec=json.loads(path.read_text())
            spec.update(framework_src=str(boot.SOURCE),blender_reference=boot.RUNTIME['blender_reference'],
                python_tool_environment=dict(self.epoch,host_packages=boot.RUNTIME['python_tools'],
                    host_guide=boot.RUNTIME['tools_guide'],rg=boot.RUNTIME['rg']))
            path.write_text(json.dumps(spec))
            write_new(Path(spec['receipt_path']).parent/'mounted_environment.json',spec)
        return subprocess.Popen(args,*positional,**kwargs)


def enable(adapter,prepared):
    import adapter as native_adapter
    epoch=dict(prepared,path='/python-tools',readonly=True,guide='/reference/agent-tools/README.md')
    native_adapter.subprocess=NamespaceProcesses(epoch)
    original=adapter._session
    def session(system,payload,folder,public):
        write_new(Path(folder)/'tool_environment.json',epoch)
        return original(system,payload,folder,public)
    adapter._session=session
    adapter.harness_identity['tool_environment']=epoch
    return epoch
