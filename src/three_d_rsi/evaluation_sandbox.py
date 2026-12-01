"""Independent, fail-closed submission extraction. GT is never mounted here."""
import json,os,signal,shutil,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from three_d_rsi.common import PROJECT,save,sha
from three_d_rsi.agent.resource_diagnostics import budgets, read_receipt, exit_reason
from three_d_rsi.geometry.mesh_io import validate_mesh
from three_d_rsi.agent.runtime_config import runtime_config, bootstrap_env
from three_d_rsi.render_profiles import manifest_lights
from three_d_rsi.resource_budget import GEOMETRY_SECONDS, RENDER_SECONDS, MEMORY_GIB
WORKERS = Path(__file__).resolve().parent / "workers"

def extract_prediction(source,output,*,timeout=None,memory_gb=MEMORY_GIB,max_triangles=20000000,cameras=None,align_center_m=None,cpu_timeout=None):
    if timeout is None:timeout=RENDER_SECONDS if cameras is not None else GEOMETRY_SECONDS
    timeout,cpu_timeout=budgets(timeout,cpu_timeout)
    runtime_config()
    source=Path(source).resolve();output=Path(output).resolve()
    if source.suffix.lower() not in {'.blend','.glb'}:raise ValueError('Only standalone .blend/.glb submissions')
    if not source.is_file():raise ValueError('Missing submission')
    if output.exists():raise ValueError('Use a fresh extraction output directory')
    if timeout<=0 or memory_gb<1 or max_triangles<1:raise ValueError('Invalid sandbox budget')
    output.parent.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='.eval-stage-',dir=output.parent) as temp:
        stage=Path(temp);stage.chmod(0o700);inp=stage/'input';work=stage/'work';root=stage/'root'
        for p in [inp,work,root]:p.mkdir()
        # Copy only one standalone submission. No source directory/GT/host symlink mounts.
        shutil.copyfile(source,inp/('submission'+source.suffix.lower()))
        original=sha(inp/('submission'+source.suffix.lower()))
        request=dict(suffix=source.suffix.lower(),max_triangles=max_triangles)
        if cameras is not None:
            cameras=json.loads(Path(cameras).read_text())
            if not 0<len(cameras['cameras'])<=64:raise ValueError('Camera budget exceeded')
            for camera in cameras['cameras']:
                w,h=camera['resolution']
                if not 1<=w<=4096 or not 1<=h<=4096:raise ValueError('Pixel budget exceeded')
            center=np.asarray(align_center_m,dtype=float)
            if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('Render alignment center required')
            request.update(cameras=cameras,align_center_m=center.tolist(),render_lights=manifest_lights(cameras))
        save(inp/'request.json',request)
        command=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--kill-child=SIGKILL','--net','--ipc','--uts',sys.executable,str(Path(__file__).resolve()),'--inside',str(root),str(inp),str(work),str(memory_gb),str(timeout),str(cpu_timeout)]
        with (stage/'extraction.log').open('w') as log:
            child=subprocess.Popen(command,env=bootstrap_env(),stdout=log,stderr=log,start_new_session=True,close_fds=True)
            timed_out=False
            try:
                code=child.wait(timeout=timeout);status='computed' if code==0 else 'extraction_error'
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait();code=child.returncode;status='extraction_timeout';timed_out=True
        resources=read_receipt(work,outer_timeout=timed_out)
        reason=resources.get('termination_reason') or exit_reason(code, encoded=True)
        if reason in {'cpu_limit','wall_limit'}:status='extraction_timeout'
        phase='bootstrap'
        if (work/'phase.json').is_file():phase=json.loads((work/'phase.json').read_text()).get('phase','bootstrap')
        if status!='computed' and phase=='render':
            status='render_timeout' if status=='extraction_timeout' else 'render_error'
        elif status!='computed' and phase=='bootstrap':
            status='bootstrap_error'
        if status=='computed':
            for name in ['prediction_mesh.npz','prediction_metadata.json']:
                if (work/name).is_symlink() or not (work/name).is_file():raise ValueError('Unsafe extraction output')
            path=work/'prediction_mesh.npz'
            with zipfile.ZipFile(path) as z:
                if sum(x.file_size for x in z.infolist())>memory_gb*1024**3//2:raise ValueError('Oversized extraction cache')
            with np.load(path,allow_pickle=False) as z:
                v=z['vertices'];f=z['faces'];owners=z['face_source_id']
            if len(f)>max_triangles or owners.shape!=(len(f),) or owners.dtype.kind not in 'iu':raise ValueError('Malformed extraction')
            validate_mesh(v,f)
            meta=json.loads((work/'prediction_metadata.json').read_text())
            if len(owners) and (owners.min()<0 or owners.max()>=len(meta['objects'])):raise ValueError('Bad source map')
        # Publish only allowlisted regular files, never worker-chosen directory trees.
        publish=stage/'publish';publish.mkdir(mode=0o700)
        if status=='computed':
            for name in ['prediction_mesh.npz','prediction_metadata.json']:shutil.copyfile(work/name,publish/name)
            if cameras is not None:
                manifest=work/'renders/cameras.json'
                if manifest.is_symlink():raise ValueError('Unsafe render manifest')
                rendered=json.loads(manifest.read_text());(publish/'renders').mkdir()
                if len(rendered['cameras'])!=len(cameras['cameras']):raise ValueError('Missing renders')
                for i,record in enumerate(rendered['cameras']):
                    name=f'view_{i:03d}.png';path=work/'renders'/name
                    if path.is_symlink() or record['image']!=name or sha(path)!=record['sha256']:raise ValueError('Invalid rendered image')
                    shutil.copyfile(path,publish/'renders'/name)
                shutil.copyfile(manifest,publish/'renders/cameras.json')
        shutil.copyfile(stage/'extraction.log',publish/'extraction.log')
        result=dict(status=status,phase=phase,returncode=code,seconds=time.monotonic()-started,source_sha256=original,backend='linux_user_mount_pid_net_ipc_uts_chroot',timeout_seconds=timeout,cpu_timeout_seconds=cpu_timeout,wall_timeout_seconds=timeout,resources=resources,termination_reason=reason,failure_origin='evaluator' if status!='computed' else None,memory_gb=memory_gb,max_triangles=max_triangles,gt_mounted=False,network=False,standalone_submission_required=True)
        save(publish/'receipt.json',result);publish.replace(output)
    return result

if __name__=='__main__':
    if len(sys.argv) not in (7,8) or sys.argv[1]!='--inside':raise SystemExit('Internal trusted bootstrap')
    # Direct execution starts without PYTHONPATH; recover only the trusted code root.
    from three_d_rsi.agent.sandbox import inside
    root,inp,work,memory,timeout=sys.argv[2:7]
    inside(root,WORKERS/'evaluator_worker.py',inp,work,memory,timeout,
           worker=WORKERS/'evaluator_worker.py',file_limit_mb=2048,cpu_timeout=sys.argv[7] if len(sys.argv)==8 else None)
