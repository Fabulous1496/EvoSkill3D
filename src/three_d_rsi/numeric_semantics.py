"""Frozen view-paired features; local weights only, no view permutation."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from three_d_rsi.common import PROJECT,sha

def validate_pairs(reference,prediction):
    reference,prediction=Path(reference),Path(prediction)
    g=json.loads((reference/'cameras.json').read_text());p=json.loads((prediction/'cameras.json').read_text())
    if g['render_profiles']!=p['render_profiles']:raise ValueError('Render profiles differ')
    gc=g['cameras'];pc=p['cameras']
    if not gc or len(gc)!=len(pc):raise ValueError('All fixed views required')
    pairs=[]
    for x,y in zip(gc,pc):
        if {k:v for k,v in x.items() if k not in {'image','sha256'}}!={k:v for k,v in y.items() if k not in {'image','sha256'}}:raise ValueError('Camera identity or geometry differs')
        paths=[]
        for root,c in [(reference,x),(prediction,y)]:
            path=(root/c['image']).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():raise ValueError('Image path mismatch')
            if 'sha256' in c and sha(path)!=c['sha256']:raise ValueError('Image hash mismatch')
            with Image.open(path) as im:
                if list(im.size)!=c['resolution']:raise ValueError('Image resolution mismatch')
            paths.append(path)
        pairs.append((x['camera_id'],*paths))
    return pairs,g

def image_scores(reference,prediction,encoder,device='cuda',reference_feature=None,reference_spec=None):
    if encoder != 'dinov2':
        raise ValueError('Only DINOv2 image semantics are supported')
    import torch
    from transformers import AutoImageProcessor,AutoModel
    pairs,cameras=validate_pairs(reference,prediction)
    spec=json.loads((PROJECT/'configs/vision_models.json').read_text())[encoder]
    if reference_feature is not None:
        if reference_spec is None or any(reference_spec.get(k)!=spec[k] for k in ('model_id','revision','features')):
            raise ValueError('Cached reference encoder configuration differs')
        if reference_spec['camera_ids'] != [p[0] for p in pairs] or len(reference_feature)!=len(pairs):
            raise ValueError('Cached reference camera order differs')
    processor=AutoImageProcessor.from_pretrained(spec['model_id'],revision=spec['revision'],local_files_only=True)
    model=AutoModel.from_pretrained(spec['model_id'],revision=spec['revision'],local_files_only=True,use_safetensors=True).to(device).eval()
    rows=[]
    with torch.inference_mode():
        for index,(cid,g,p) in enumerate(pairs):
            with Image.open(g) as gi,Image.open(p) as pi:
                imgs=[gi.convert('RGB'),pi.convert('RGB')] if reference_feature is None else [pi.convert('RGB')]
                inputs=processor(images=imgs,return_tensors='pt').to(device)
            f=model(**inputs).pooler_output
            if not torch.isfinite(f).all() or (f.norm(dim=-1)<=1e-12).any():raise ValueError('Invalid visual feature')
            f=torch.nn.functional.normalize(f.float(),dim=-1)
            if reference_feature is not None:
                ref=torch.as_tensor(reference_feature[index],device=device,dtype=torch.float32)
                if ref.shape != f[0].shape or not torch.isfinite(ref).all() or ref.norm()<=1e-12:
                    raise ValueError('Invalid cached reference feature')
                f=torch.stack([torch.nn.functional.normalize(ref,dim=-1),f[0]])
            rows.append(dict(camera_id=cid,cosine=float(torch.clamp((f[0]*f[1]).sum(),-1,1))))
    return dict(status='computed',score=float(np.mean([x['cosine'] for x in rows])),coverage=1.,expected_views=len(pairs),paired_views=len(pairs),per_view=rows,**spec,preprocessing=processor.to_dict(),reference_camera_sha256=sha(Path(reference)/'cameras.json'),render_verification=sorted({x.get('lighting_verification','recorded_profile') for x in cameras['render_profiles'].values()}))

def uni3d_score(g,a,pv,pf,device='cuda'):
    import torch
    from three_d_rsi.uni3d import Uni3DScorer
    from three_d_rsi.geometry.surface_sampling import sample
    scorer=Uni3DScorer(device);scorer.load();spec=scorer.spec
    reference=g['features']['uni3d']
    if reference.get('status','computed')!='computed':raise ValueError('No reference Uni3D feature')
    for key in ['model_id','revision','filename','n_points','rgb','seed']:
        if spec[key]!=reference[key]:raise ValueError('Reference encoder configuration mismatch')
    checkpoint_sha=sha(scorer.checkpoint)
    if 'checkpoint_sha256' in reference and checkpoint_sha!=reference['checkpoint_sha256']:raise ValueError('Uni3D checkpoint hash differs')
    points,_=sample(pv,pf,g['protocol']['surface_samples'],g['protocol']['seed'])
    idx=np.random.default_rng(spec['seed']).choice(len(points),spec['n_points'],False);points=points[idx];points-=points.mean(0);points/=np.linalg.norm(points,axis=1).max()
    cloud=np.concatenate([points,np.full_like(points,spec['rgb'])],axis=1).astype(np.float32)
    with torch.inference_mode():f=scorer.model(torch.from_numpy(cloud).unsqueeze(0).to(device));f=torch.nn.functional.normalize(f.float(),dim=-1)
    if not torch.isfinite(f).all():raise ValueError('Invalid Uni3D feature')
    score=np.clip(np.dot(f.cpu().numpy()[0],a['feature_uni3d']),-1,1)
    return dict(status='computed',score=float(score),**spec,checkpoint_sha256=checkpoint_sha)
