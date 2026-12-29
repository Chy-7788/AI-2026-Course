# Copyright (c) OpenMMLab. All rights reserved.
"""ViTDet style simple feature pyramid for single-scale ViT backbones."""
from typing import List, Tuple

import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS

__all__ = ['SimpleFPN']


@MODELS.register_module()
class SimpleFPN(BaseModule):
    """Simple feature pyramid used by ViTDet.

    It turns a single-scale ViT feature map (stride ``patch_size``) into four
    levels with strides (patch/2, patch, 2*patch, 4*patch) by one transposed
    convolution and two strided convolutions.

    Args:
        in_channels (int): Channels of the input ViT feature. Default: 768.
        out_channels (int): Channels of every output level. Default: 256.
        num_outs (int): Number of output levels, must be 4. Default: 4.
        norm_cfg (dict): Config of the normalization layer. Default: GN.
        init_cfg: Standard mmengine init config.
    """

    def __init__(self,
                 in_channels: int = 768,
                 out_channels: int = 256,
                 num_outs: int = 4,
                 norm_cfg: dict = dict(type='GN', num_groups=32),
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        assert num_outs == 4, 'SimpleFPN only supports 4 output levels'
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs

        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 2, 2),
            build_norm_layer(norm_cfg, out_channels)[1], nn.GELU())
        self.fpn2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            build_norm_layer(norm_cfg, out_channels)[1], nn.GELU())
        self.fpn3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 2, 1),
            build_norm_layer(norm_cfg, out_channels)[1], nn.GELU())
        self.fpn4 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 2, 1),
            build_norm_layer(norm_cfg, out_channels)[1], nn.GELU())

    def forward(self, x) -> Tuple[Tensor, ...]:
        """Forward.

        Args:
            x (Tensor | Sequence[Tensor]): The ViT feature map, or the
                multi-level outputs of the backbone (only the last one is
                used).

        Returns:
            tuple[Tensor]: Four feature maps with strides (p/2, p, 2p, 4p).
        """
        if isinstance(x, (list, tuple)):
            x = x[-1]
        p2 = self.fpn2(x)      # stride p
        p1 = self.fpn1(x)      # stride p/2
        p3 = self.fpn3(p2)     # stride 2p
        p4 = self.fpn4(p3)     # stride 4p
        return (p1, p2, p3, p4)
