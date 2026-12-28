# -*- coding: utf-8 -*-
"""双流 RGB-D backbone（ResNet 版），支持两种融合方式：

- 'sum'  : 1×1 conv 把深度通道投到 RGB 通道数后直接相加（默认，和之前实验一致）
- 'gate' : 先 concat，再用 1×1 conv + sigmoid 学出空间门控，按门控加权深度特征

    out = fr + gate(fr, fd) * fd_proj

设计要点
- 深度图复制成 3 通道喂给第二个 ResNet：可直接用 ImageNet 预训练权重，
  **完全不动 RGB 分支的 stem**，避免"扩通道破坏预训练"的问题。
- 输入是 4 通道 (B,4,H,W)：前 3 是 BGR，第 4 是归一化深度（LoadDepthFromFile 产生）。

放置：复制到 <mmdet>/mmdet/models/backbones/，
并在 <mmdet>/mmdet/models/backbones/__init__.py 末尾加：
    from .rgbd_fusion import RGBDResNetFusion
"""
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

from mmdet.registry import MODELS

from .resnet import ResNet

_CHANNELS = {
    18: (64, 128, 256, 512),
    34: (64, 128, 256, 512),
    50: (256, 512, 1024, 2048),
    101: (256, 512, 1024, 2048),
}


class FusionBlock(nn.Module):
    """把一个尺度的深度特征融进 RGB 特征。"""

    def __init__(self, c_rgb, c_dpt, mode='sum', norm_cfg=dict(type='BN')):
        super().__init__()
        self.mode = mode
        self.proj = ConvModule(c_dpt, c_rgb, kernel_size=1,
                               norm_cfg=norm_cfg, act_cfg=dict(type='ReLU'))
        if mode == 'gate':
            self.gate = nn.Sequential(
                nn.Conv2d(c_rgb * 2, c_rgb, kernel_size=1, bias=True),
                nn.Sigmoid())

    def forward(self, fr, fd):
        fd = self.proj(fd)
        if self.mode == 'sum':
            return fr + fd
        g = self.gate(torch.cat([fr, fd], dim=1))
        return fr + g * fd


@MODELS.register_module()
class RGBDResNetFusion(BaseModule):
    """RGB + 深度双流 backbone（ResNet），输出多尺度融合特征给 FPN。"""

    def __init__(self,
                 depth=50,
                 depth_backbone=18,
                 num_stages=4,
                 out_indices=(0, 1, 2, 3),
                 frozen_stages=1,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 style='pytorch',
                 in_channels=4,
                 fusion='sum',
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg=None)
        common = dict(num_stages=num_stages, out_indices=out_indices,
                      frozen_stages=frozen_stages, norm_cfg=norm_cfg,
                      norm_eval=norm_eval, style=style)
        self.rgb = ResNet(
            depth=depth, in_channels=3, **common,
            init_cfg=init_cfg or dict(
                type='Pretrained', checkpoint=f'torchvision://resnet{depth}'))
        self.dpt = ResNet(
            depth=depth_backbone, in_channels=3, **common,
            init_cfg=dict(type='Pretrained',
                          checkpoint=f'torchvision://resnet{depth_backbone}'))

        c_rgb = _CHANNELS[depth]
        c_dpt = _CHANNELS[depth_backbone]
        self.fuse = nn.ModuleList([
            FusionBlock(c_rgb[i], c_dpt[i], mode=fusion, norm_cfg=norm_cfg)
            for i in range(len(out_indices))
        ])
        self.fusion = fusion
        self.out_channels = tuple(c_rgb[i] for i in out_indices)

    def forward(self, x):
        rgb = x[:, :3]
        d3 = x[:, 3:4].repeat(1, 3, 1, 1)
        fr = self.rgb(rgb)
        fd = self.dpt(d3)
        return tuple(self.fuse[i](fr[i], fd[i]) for i in range(len(fr)))
