"""Deterministic PyTorch implementations of FPS and gather (no CUDA extension).

Same sampling operation as the inference adaptation in 3DCodeBench, with a
fixed initial point instead of an unseeded random start. No learned layers.
"""
import torch


def furthest_point_sample(data, number):
    batch, count, _ = data.shape
    if number<1 or number>count:raise ValueError('FPS group count exceeds cloud size')
    selected=torch.empty(batch,number,dtype=torch.long,device=data.device)
    distance=torch.full((batch,count),float('inf'),device=data.device)
    farthest=torch.zeros(batch,dtype=torch.long,device=data.device)
    batch_idx=torch.arange(batch,device=data.device)
    for i in range(number):
        selected[:,i]=farthest
        centroid=data[batch_idx,farthest].unsqueeze(1)
        distance=torch.minimum(distance,((data-centroid)**2).sum(-1))
        farthest=distance.argmax(-1)
    return selected.int()


def gather_operation(features, idx):
    return torch.gather(features,2,idx.long().unsqueeze(1).expand(-1,features.size(1),-1))
