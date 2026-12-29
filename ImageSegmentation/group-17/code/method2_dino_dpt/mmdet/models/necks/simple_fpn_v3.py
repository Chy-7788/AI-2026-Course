# Copyright (c) OpenMMLab. All rights reserved.
"""ViTDet simple feature pyramid aligned to ViTDet's scales (v3).

ViTDet uses strides (4, 8, 16, 32) on top of a patch-16 ViT.  Under patch 14
the equivalent scales are (3.5, 7, 14, 28), i.e. one level finer than our
previous ``SimpleFPN`` (7, 14, 28, 56) and one level coarser dropped.

Keeping exactly four levels means ``level_embed`` and every
``MultiScaleDeformableAttention`` keep their original shapes, so the existing
checkpoint loads unchanged.

No lateral / top-down fusion is used, same as ViTDet.
"""
from typing import Tuple

import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS

__all__ = ['SimpleFPNv3']


@MODELS.register_module()
class SimpleFPNv3(BaseModule):
    """4-level simple pyramid at strides (patch/4, patch/2, patch, 2*patch).

    For patch 14 and a 1036 input that is (296, 148, 74, 37) -> strides
    (3.5, 7, 14, 28).

    Args:
        in_channels (int): Channels of the input ViT feature. Default: 768.
        out_channels (int): Channels of every output level. Default: 256.
        norm_cfg (dict): Normalization config.
    """

    def __init__(self,
                 in_channels: int = 768,
                 out_channels: int = 256,
                 norm_cfg: dict = dict(type='GN', num_groups=32),
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels

        norm = dict(norm_cfg)
        self.fpn2 = nn.Sequential(          # 1/14
            nn.Conv2d(in_channels, out_channels, 1),
            build_norm_layer(norm, out_channels)[1], nn.GELU())
        self.fpn1 = nn.Sequential(          # 1/7
            nn.ConvTranspose2d(out_channels, out_channels, 2, 2),
            build_norm_layer(norm, out_channels)[1], nn.GELU())
        self.fpn0 = nn.Sequential(          # 1/3.5  (new, ViTDet's stride 4)
            nn.ConvTranspose2d(out_channels, out_channels, 2, 2),
            build_norm_layer(norm, out_channels)[1], nn.GELU())
        self.fpn3 = nn.Sequential(          # 1/28
            nn.Conv2d(out_channels, out_channels, 3, 2, 1),
            build_norm_layer(norm, out_channels)[1], nn.GELU())

    def forward(self, x) -> Tuple[Tensor, ...]:
        if isinstance(x, (list, tuple)):
            x = x[-1]
        p2 = self.fpn2(x)      # 1/14
        p1 = self.fpn1(p2)     # 1/7
        p0 = self.fpn0(p1)     # 1/3.5
        p3 = self.fpn3(p2)     # 1/28
        return (p0, p1, p2, p3)
