"""Trusted extraction bootstrap: no submitted Python, GT, or credentials mounted."""
import os,sys,json
from pathlib import Path
available=sorted(os.sched_getaffinity(0))
if len(available)>2:
    start=int.from_bytes(os.urandom(4),'little')%len(available)
    available=available[start:]+available[:start]
os.sched_setaffinity(0,available[:2])
sys.path.insert(0,'/runtime')
import numpy as np
import bpy
bpy.context.preferences.filepaths.use_scripts_auto_execute=False
bpy.context.preferences.filepaths.save_version=0
spec=json.loads(Path('/input/request.json').read_text())
source='/input/submission'+spec['suffix']
Path('/work/phase.json').write_text(json.dumps({'phase':'prediction'}))
if spec['suffix']=='.blend':bpy.ops.wm.open_mainfile(filepath=source,load_ui=False,use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=source)
scene=bpy.context.scene;scene.frame_set(1)
scale=float(scene.unit_settings.scale_length)
if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid unit scale')
verts=[];faces=[];owners=[];objects=[];offset=0;face_offset=0
# Evaluate instances and modifiers, including Geometry Nodes output exposed as mesh instances.
deps=bpy.context.evaluated_depsgraph_get()
for instance in deps.object_instances:
    obj=instance.object
    if obj.type not in {'MESH','CURVE','SURFACE','FONT','META'} or obj.hide_render:continue
    mesh=obj.to_mesh(preserve_all_data_layers=False,depsgraph=deps)
    if mesh is None:continue
    try:
        mesh.calc_loop_triangles()
        if not len(mesh.loop_triangles):continue
        v=np.empty((len(mesh.vertices),3),np.float64);mesh.vertices.foreach_get('co',v.ravel())
        mat=np.asarray(instance.matrix_world,dtype=np.float64);v=(v@mat[:3,:3].T+mat[:3,3])*scale
        f=np.empty((len(mesh.loop_triangles),3),np.int32);mesh.loop_triangles.foreach_get('vertices',f.ravel())
        if np.linalg.det(mat[:3,:3])<0:f=f[:,[0,2,1]]
        if not np.isfinite(v).all():raise ValueError('Nonfinite mesh')
        sid=len(objects);verts.append(v);faces.append(f+offset);owners.append(np.full(len(f),sid,np.int32))
        objects.append(dict(source_id=sid,face_start=face_offset,face_count=len(f),instance=bool(instance.is_instance)))
        offset+=len(v);face_offset+=len(f)
        if face_offset>spec['max_triangles']:raise ValueError('Triangle budget exceeded')
    finally:obj.to_mesh_clear()
if not faces:raise ValueError('No evaluated triangles')
v=np.concatenate(verts);f=np.concatenate(faces);owner=np.concatenate(owners)
np.savez('/work/prediction_mesh.npz',vertices=v,faces=f,face_source_id=owner)
Path('/work/prediction_metadata.json').write_text(json.dumps(dict(schema_version='isolated_prediction-1',units='m',frame=1,objects=objects,vertices=len(v),triangles=len(f),unit_scale_length=scale)))
if 'cameras' in spec:
    Path('/work/phase.json').write_text(json.dumps({'phase':'render'}))
    import hashlib,copy
    from mathutils import Matrix
    manifest=copy.deepcopy(spec['cameras']);shift=np.asarray(spec['align_center_m'])-(v.min(0)+v.max(0))/2
    for obj in list(scene.objects):
        if obj.type in {'CAMERA','LIGHT'}:bpy.data.objects.remove(obj,do_unlink=True)
    transform=np.eye(4);transform[:3,:3]*=scale;transform[:3,3]=shift
    for obj in list(scene.objects):
        if obj.parent is None:obj.matrix_world=Matrix(transform)@obj.matrix_world
    scene.unit_settings.scale_length=1.;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.render.threads_mode='FIXED';scene.render.threads=2
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.resolution_percentage=100
    scene.render.film_transparent=False;scene.render.use_compositing=False;scene.render.use_sequencer=False
    output=Path('/work/renders');output.mkdir()
    for i,c in enumerate(manifest['cameras']):
        for obj in list(scene.objects):
            if obj.type in {'CAMERA','LIGHT'}:bpy.data.objects.remove(obj,do_unlink=True)
        profile=manifest['render_profiles'][c['render_profile']]
        if profile['engine']!='CYCLES':raise ValueError('Unsupported render engine')
        scene.cycles.samples=int(profile['samples']);scene.cycles.use_denoising=bool(profile['denoising']);scene.cycles.seed=20261029
        scene.view_settings.view_transform=profile['view_transform'];scene.view_settings.exposure=float(profile['exposure']);scene.view_settings.gamma=1
        world=bpy.data.worlds.new('FrozenWorld');world.use_nodes=True;scene.world=world
        bg=world.node_tree.nodes.get('Background');bg.inputs['Color'].default_value=profile['world_color'];bg.inputs['Strength'].default_value=profile['world_strength']
        for light in spec['render_lights'][c['render_profile']]:
            data=bpy.data.lights.new('FrozenLight',light['type']);data.energy=float(light['energy'])
            if light['type']=='AREA':data.shape=light['shape'];data.size=float(light['size_m'])
            obj=bpy.data.objects.new('FrozenLight',data);scene.collection.objects.link(obj);obj.matrix_world=Matrix(light['T_world_from_light'])
        data=bpy.data.cameras.new('FrozenCamera');data.type=c['projection'];data.clip_start=c['near_m'];data.clip_end=c['far_m']
        if data.type=='ORTHO':data.ortho_scale=c['ortho_scale_m']
        elif data.type=='PERSP':
            for key in ['lens_mm','sensor_width_mm','sensor_height_mm','sensor_fit','shift_x','shift_y']:
                setattr(data,{'lens_mm':'lens','sensor_width_mm':'sensor_width','sensor_height_mm':'sensor_height'}.get(key,key),c[key])
        else:raise ValueError('Unsupported camera projection')
        camera=bpy.data.objects.new('FrozenCamera',data);scene.collection.objects.link(camera);camera.matrix_world=Matrix(c['T_world_from_camera']);scene.camera=camera
        W,H=c['resolution'];scene.render.resolution_x=W;scene.render.resolution_y=H
        scene.render.pixel_aspect_x,scene.render.pixel_aspect_y=c.get('pixel_aspect',[1,1]);scene.view_layers[0].update()
        projection=np.asarray(camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=W,y=H,scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y))
        pixel=np.array([[W/2,0,0,W/2],[0,-H/2,0,H/2],[0,0,0,1.]])@projection
        actual=pixel[:2] if data.type=='ORTHO' else pixel[:,:3]@np.diag([1,-1,-1])
        if data.type=='PERSP':actual/=actual[2,2]
        expected=np.asarray(c['camera_to_pixel'] if data.type=='ORTHO' else c['K'])
        if not np.allclose(actual,expected,rtol=1e-5,atol=1e-3):raise ValueError('Frozen camera reconstruction mismatch')
        name=f'view_{i:03d}.png';scene.render.filepath=str(output/name);bpy.ops.render.render(write_still=True)
        c['image']=name;c['sha256']=hashlib.sha256((output/name).read_bytes()).hexdigest()
    manifest['render_alignment']='global_bbox_center_translation_xyz'
    (output/'cameras.json').write_text(json.dumps(manifest))
