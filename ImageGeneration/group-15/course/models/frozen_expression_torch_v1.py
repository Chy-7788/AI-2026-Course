"""Frozen original MediaPipe expression nets, differentiable fixed-ROI wrapper.

Detector ROIs are extracted by the official CPU task, then detached. This is
not a differentiable detector and does not imply identity-free features.
"""
from pathlib import Path
import json,math
import torch
from torch import nn
from torch.nn import functional as F
from .frozen_lite_torch_v2 import FrozenLiteTorchV2
ROOT=Path(__file__).resolve().parents[2]

class FrozenExpressionTorchV1(nn.Module):
    def __init__(self,padding='zeros',sampling_offset=.5):
        super().__init__();assert padding in ['zeros','border'] and sampling_offset in [0.,.5]
        self.landmarks=FrozenLiteTorchV2('landmarks');self.blendshapes=FrozenLiteTorchV2('blendshapes')
        meta=json.loads((ROOT/'weights/mediapipe/frozen_torch_graph_v1/graph.json').read_text())
        self.register_buffer('subset',torch.tensor(meta['landmark_subset'],dtype=torch.long));self.names=meta['blendshape_names']
        self.padding=padding;self.sampling_offset=sampling_offset
        self.eval().requires_grad_(False)

    def forward(self,rgb,detector_rect):
        assert rgb.shape==(1,3,256,256) and rgb.dtype==torch.float32
        xc,yc,w,h,rotation=[detector_rect[k] for k in ['x_center','y_center','width','height','rotation']]
        # The pinned official detector graph expands each side by1.5.
        w*=1.5;h*=1.5;c=math.cos(rotation);s=math.sin(rotation)
        axis=(torch.arange(256,device=rgb.device,dtype=rgb.dtype)+self.sampling_offset)/256-.5
        yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        sample_x=xc+c*xx*w-s*yy*h;sample_y=yc+s*xx*w+c*yy*h
        grid=torch.stack([2*sample_x-1,2*sample_y-1],dim=-1).unsqueeze(0)
        crop=F.grid_sample(rgb,grid,mode='bilinear',padding_mode=self.padding,align_corners=False)
        raw=self.landmarks(crop.permute(0,2,3,1));local=raw[0].reshape(1,478,3)/256
        x=local[...,0]-.5;y=local[...,1]-.5
        px=xc+c*x*w-s*y*h;py=yc+s*x*w+c*y*h
        xy=torch.stack([px,py],dim=-1)
        blend=self.blendshapes(xy[:,self.subset]*256)[0].reshape(1,52)
        aperture=(xy[:,13]-xy[:,14]).norm(dim=-1)/(xy[:,78]-xy[:,308]).norm(dim=-1).clamp_min(1e-6)
        return dict(blendshapes=blend,landmarks_xy=xy,mouth_aperture=aperture,crop=crop,presence_logit=raw[1],tongue_score=raw[2])
