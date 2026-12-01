"""Explicit Linux/bpy deployment inputs; no workspace or credential discovery."""
import json,os,re
from pathlib import Path


def runtime_config():
    value=os.environ.get('RSI_RUNTIME_CONFIG')
    if not value:raise RuntimeError('Set RSI_RUNTIME_CONFIG to a deployment JSON; see docs/rsi.md')
    path=Path(value).resolve()
    spec=json.loads(path.read_text())
    required={'python_executable','python_home','python_version','packages'}
    if not required <= set(spec) or set(spec)-required-{'library_dir'}:
        raise ValueError('Invalid RSI runtime configuration keys')
    if not re.fullmatch(r'3\.(11|12)',spec['python_version']):
        raise ValueError('Use a Python 3.11/3.12 runtime compatible with the installed bpy')
    for key in required-{'python_version'} | ({'library_dir'} if spec.get('library_dir') else set()):
        p=Path(spec[key])
        if not p.is_absolute() or not p.exists():raise ValueError('Missing absolute runtime path: '+key)
        spec[key]=str(p.resolve())
    executable=Path(spec['python_executable'])
    if not executable.is_file() or not os.access(executable,os.X_OK):raise ValueError('Invalid runtime Python executable')
    lib=Path(spec['python_home'])/('lib/python'+spec['python_version'])
    if not (lib/'site-packages').is_dir():raise ValueError('Runtime requires a standard lib/pythonX.Y/site-packages layout')
    if not (Path(spec['packages'])/'bpy').exists() or not (Path(spec['packages'])/'numpy').exists():
        raise ValueError('Dedicated runtime packages must contain bpy and numpy')
    if not Path('/usr/bin/unshare').is_file() or not Path('/bin/mount').is_file():
        raise RuntimeError('RSI execution requires Linux unshare and mount')
    return spec


def bootstrap_env():
    # The bootstrap can read deployment paths before chroot; the final worker
    # receives clean_env(), without this variable or the controller's secrets.
    runtime_config()
    return {'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1',
            'RSI_RUNTIME_CONFIG':str(Path(os.environ['RSI_RUNTIME_CONFIG']).resolve())}
