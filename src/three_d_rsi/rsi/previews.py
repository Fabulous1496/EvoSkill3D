"""Bounded prediction-only closeups for training Evolver; never mount GT geometry."""
import shutil,time
from pathlib import Path
import numpy as np
from three_d_rsi.common import sha
from three_d_rsi.evaluation_sandbox import extract_prediction
from three_d_rsi.metrics import clean_location
from .store import read,atomic

MAX_IMAGES=2

def validate_request(views,scores):
    if not isinstance(views,list) or not 1<=len(views)<=MAX_IMAGES:
        raise ValueError('At most two preview images per round')
    rows={r['region_id']:r for r in scores.get('regional_feedback',[])};selected=[]
    for view in views:
        if not isinstance(view,dict) or set(view)-{'region_id','direction','zoom'} or not {'region_id','direction'}<=set(view):
            raise ValueError('Preview view requires region_id and camera direction')
        rid=view['region_id'];direction=view['direction'];zoom=view.get('zoom',1.)
        if type(rid) is not int or rid not in rows or clean_location(rows[rid].get('location')) is None:
            raise ValueError('Preview requires a scored region with a valid location')
        if not isinstance(direction,list) or len(direction)!=3 or any(type(x) not in (int,float) for x in direction):
            raise ValueError('Camera direction requires three finite numbers')
        norm=float(np.linalg.norm(direction))
        if not np.isfinite(norm) or not 1e-8<=norm<=1e6:
            raise ValueError('Invalid camera direction')
        if type(zoom) not in (int,float) or not np.isfinite(zoom) or not .5<=zoom<=2.:
            raise ValueError('Preview zoom must be between 0.5 and 2')
        selected.append(dict(**rows[rid],direction=(np.array(direction)/norm).tolist(),zoom=float(zoom)))
    return selected

def camera_manifest(rows,diagonal):
    if not np.isfinite(diagonal) or diagonal<=0:raise ValueError('Invalid preview scale')
    cameras=[];profiles={}
    for index,row in enumerate(rows):
        loc=row['location'];target=np.array(loc['center'])*diagonal
        span=max(float(np.linalg.norm(np.array(loc['bbox_max'])-loc['bbox_min']))*diagonal,.01*diagonal)
        z=np.array(row['direction']);up=[0.,1.,0.] if abs(z[2])>.99 else [0.,0.,1.]
        x=np.cross(up,z);x/=np.linalg.norm(x);y=np.cross(z,x)
        pose=np.eye(4);pose[:3,:3]=np.column_stack([x,y,z]);pose[:3,3]=target+3*span*z
        scale=1.4*span/row['zoom'];profile='preview_'+str(index)
        profiles[profile]=dict(engine='CYCLES',samples=16,denoising=True,view_transform='AgX',exposure=0,
            world_color=[.3,.3,.3,1.],world_strength=.4,
            lights=[dict(type='AREA',shape='DISK',energy=20*diagonal**2,size_m=2*diagonal,T_world_from_light=pose.tolist())])
        cameras.append(dict(camera_id=profile,image=f'view_{index:03d}.png',resolution=[512,512],projection='ORTHO',
            T_world_from_camera=pose.tolist(),near_m=.0001*diagonal,far_m=20*diagonal+6*span,
            ortho_scale_m=scale,camera_to_pixel=[[512/scale,0,0,256],[0,-512/scale,0,256]],render_profile=profile))
    return dict(cameras=cameras,render_profiles=profiles)

def render_previews(prediction,scores,views,diagonal,output):
    rows=validate_request(views,scores);output=Path(output)
    identity=dict(prediction_sha256=sha(prediction),views=views,diagonal=float(diagonal),locations=[r['location'] for r in rows])
    if (output/'request.json').exists():
        if read(output/'request.json')!=identity:raise ValueError('Preview request changed within a round')
        if (output/'receipt.json').exists():return read(output/'receipt.json')
        # A request interrupted after rendering is not rendered again under the same round budget.
        result=dict(status='interrupted',views=views,seconds=0,public=None)
        atomic(output/'receipt.json',result);return result
    output.mkdir(parents=True,exist_ok=True);atomic(output/'request.json',identity)
    start=time.monotonic();manifest=output/'render_cameras.json';atomic(manifest,camera_manifest(rows,diagonal))
    try:
        receipt=extract_prediction(prediction,output/'rendered',timeout=120,cameras=manifest,align_center_m=[0,0,0])
        status=receipt['status'];public=None
        if status=='computed':
            public=output/'public';public.mkdir()
            cameras=[]
            for index,row in enumerate(rows):
                name=f'view_{index:03d}.png';shutil.copyfile(output/'rendered/renders'/name,public/name)
                cameras.append(dict(camera_id='preview_'+str(index),image=name,
                    region_id=row['region_id'],location=row['location'],direction=row['direction'],zoom=row['zoom'],source='generated_prediction_only'))
            # Deliberately exclude physical camera transforms, GT scale and the extracted mesh.
            atomic(public/'cameras.json',dict(cameras=cameras,kind='prediction_region_closeups',view='Evolver-selected direction and zoom; occlusion is possible'))
        result=dict(status=status,views=views,seconds=time.monotonic()-start,public=str(public) if public else None)
    except (ValueError,OSError,RuntimeError) as exc:
        result=dict(status='preview_failed',views=views,seconds=time.monotonic()-start,public=None,error=type(exc).__name__)
    atomic(output/'receipt.json',result);return result
