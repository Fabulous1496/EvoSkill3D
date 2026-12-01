"""Pretrained Uni3D-Giant paired 3D semantic cosine; geometry-only neutral RGB."""
import json
import time
import types
from pathlib import Path
import numpy as np
from three_d_rsi.common import PROJECT,sha


class Uni3DScorer:
    def __init__(self,device='cuda'):
        self.device=device;self.model=None
        self.spec=json.loads((PROJECT/'configs/uni3d.json').read_text())

    def load(self):
        if self.model is not None:return
        import torch
        import timm
        from huggingface_hub import hf_hub_download
        from three_d_rsi.vendor.uni3d.point_encoder import PointcloudEncoder
        if self.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Uni3D requires a Slurm GPU allocation or explicit CPU device')
        checkpoint=hf_hub_download(self.spec['model_id'],self.spec['filename'],revision=self.spec['revision'],local_files_only=True)
        sd=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        if 'module' in sd:sd=sd['module']
        if 'state_dict' in sd:sd=sd['state_dict']
        sd={k.removeprefix('module.'):v for k,v in sd.items()}
        args=types.SimpleNamespace(pc_feat_dim=1408,embed_dim=1024,group_size=64,num_group=512,pc_encoder_dim=512,patch_dropout=0.0)
        # Infer only the unused classifier width; all trained point-encoder tensors load strictly.
        head=sd.get('point_encoder.visual.head.weight')
        backbone=timm.create_model('eva_giant_patch14_560',pretrained=False,num_classes=head.shape[0] if head is not None else 0,drop_path_rate=0.0)
        class Uni3D(torch.nn.Module):
            def __init__(self):
                super().__init__();self.logit_scale=torch.nn.Parameter(torch.ones([])*np.log(1/.07))
                self.point_encoder=PointcloudEncoder(backbone,args)
            def forward(self,pc):return self.point_encoder(pc[:,:,:3].contiguous(),pc[:,:,3:].contiguous())
        model=Uni3D()
        model.load_state_dict(sd,strict=True)
        self.model=model.to(device=self.device,dtype=torch.float32).eval()
        self.checkpoint=checkpoint

    def cosine(self,gt_points,pred_points):
        import torch
        self.load();start=time.monotonic();embeddings=[]
        for points in [gt_points,pred_points]:
            rgb=np.full_like(points,self.spec['rgb'])
            cloud=np.concatenate([points,rgb],axis=1).astype(np.float32)
            with torch.inference_mode():
                feature=self.model(torch.from_numpy(cloud).unsqueeze(0).to(self.device))
                if not torch.isfinite(feature).all() or feature.norm()<=1e-12:raise RuntimeError('Invalid Uni3D embedding')
                embeddings.append(torch.nn.functional.normalize(feature.float(),dim=-1))
        score=float(torch.clamp((embeddings[0]*embeddings[1]).sum(),-1,1).item())
        return dict(status='computed',cosine_similarity=score,encoder='Uni3D-Giant',model_id=self.spec['model_id'],revision=self.spec['revision'],
                    checkpoint_file=self.spec['filename'],embedding_dimensions=1024,n_points=len(gt_points),
                    normalization='independent centroid and unit bounding sphere; no yaw fitting',rgb_policy='constant 0.4 for both clouds; geometry-only semantic variant',
                    fps='deterministic PyTorch farthest-point sampling, initial index 0',device=self.device,seconds=time.monotonic()-start)
