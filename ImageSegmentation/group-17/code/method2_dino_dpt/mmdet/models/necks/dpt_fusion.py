# Copyright (c) OpenMMLab. All rights reserved.
"""DPT (Dense Prediction Transformer) decoder used as a dense feature
extractor for instance mask prediction.

The module follows ``mmseg.models.decode_heads.DPTHead`` (the OpenMMLab
re-implementation of `DPT <https://arxiv.org/abs/2103.13413>`_) so that the
ADE20K DPT weights can be loaded after a simple prefix remapping. The only
differences are:

* it consumes 4D feature maps instead of ``(tokens, cls_token)`` tuples;
* the dense classification head (``cls_seg``) is dropped;
* the output is interpolated to a fixed ``out_stride`` (1/4 by default) so
  that it can be consumed by a standard RoIAlign.
"""
import math
from typing import List, Sequence

import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS

__all__ = ['DPTFusion']


class PreActResidualConvUnit(nn.Module):

    def __init__(self, in_channels: int, act_cfg: dict, norm_cfg: dict) -> None:
        super().__init__()
        self.conv1 = ConvModule(
            in_channels, in_channels, 3, padding=1, norm_cfg=norm_cfg,
            act_cfg=act_cfg, bias=False, order=('act', 'conv', 'norm'))
        self.conv2 = ConvModule(
            in_channels, in_channels, 3, padding=1, norm_cfg=norm_cfg,
            act_cfg=act_cfg, bias=False, order=('act', 'conv', 'norm'))

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.conv1(x)) + x


class FeatureFusionBlock(nn.Module):
    """Residual fusion block with 2x upsampling."""

    def __init__(self, in_channels: int, act_cfg: dict, norm_cfg: dict,
                 align_corners: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.align_corners = align_corners
        self.project = ConvModule(
            in_channels, self.out_channels, 1, act_cfg=None, bias=True)
        self.res_conv_unit1 = PreActResidualConvUnit(
            in_channels=in_channels, act_cfg=act_cfg, norm_cfg=norm_cfg)
        self.res_conv_unit2 = PreActResidualConvUnit(
            in_channels=in_channels, act_cfg=act_cfg, norm_cfg=norm_cfg)

    def forward(self, *inputs: Tensor) -> Tensor:
        x = inputs[0]
        if len(inputs) == 2:
            res = inputs[1]
            if x.shape[2:] != res.shape[2:]:
                res = F.interpolate(
                    res, size=x.shape[2:], mode='bilinear',
                    align_corners=False)
            if self.res_conv_unit1 is not None:
                x = x + self.res_conv_unit1(res)
        x = self.res_conv_unit2(x)
        x = F.interpolate(
            x, scale_factor=2, mode='bilinear',
            align_corners=self.align_corners)
        return self.project(x)


class ReassembleBlocks(nn.Module):
    """Project ViT features and build a coarse pyramid by resampling."""

    def __init__(self, in_channels: int = 768,
                 out_channels: Sequence[int] = (96, 192, 384, 768),
                 patch_size: int = 14) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.projects = nn.ModuleList([
            ConvModule(in_channels, oc, kernel_size=1, act_cfg=None)
            for oc in out_channels
        ])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1),
        ])

    def forward(self, inputs: Sequence[Tensor]) -> List[Tensor]:
        out = []
        for i, x in enumerate(inputs):
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            out.append(x)
        return out


@MODELS.register_module()
class DPTFusion(BaseModule):
    """DPT decoder producing a dense feature map for mask prediction.

    Args:
        embed_dims (int): Channels of the ViT features. Default: 768.
        post_process_channels (Sequence[int]): Intermediate channels of the
            four reassembled levels. Default: (96, 192, 384, 768).
        channels (int): Channels of the fused feature map. Default: 256.
        patch_size (int): ViT patch size, used to recover the image grid.
            Default: 14.
        num_fusion_blocks (int): How many fusion blocks to apply. The
            original DPT uses 4 (output stride 2), we use 3 by default which
            lands at stride ~3.5 and is then interpolated to ``out_stride``.
        out_stride (int): Output stride w.r.t. the input image. Default: 4.
        act_cfg (dict): Activation config of the fusion blocks.
        norm_cfg (dict): Normalization config. GN is recommended when the
            batch size per GPU is small.
    """

    def __init__(self,
                 embed_dims: int = 768,
                 post_process_channels: Sequence[int] = (96, 192, 384, 768),
                 channels: int = 256,
                 patch_size: int = 14,
                 num_fusion_blocks: int = 3,
                 out_stride: int = 4,
                 act_cfg: dict = dict(type='ReLU'),
                 norm_cfg: dict = dict(type='GN', num_groups=32),
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        assert len(post_process_channels) == 4
        assert 1 <= num_fusion_blocks <= 4
        self.patch_size = patch_size
        self.channels = channels
        self.num_fusion_blocks = num_fusion_blocks
        self.out_stride = out_stride

        self.reassemble_blocks = ReassembleBlocks(
            embed_dims, post_process_channels, patch_size)
        self.convs = nn.ModuleList([
            ConvModule(ch, channels, 3, padding=1, act_cfg=None, bias=False)
            for ch in post_process_channels
        ])
        # NOTE: only ``num_fusion_blocks`` blocks are instantiated.  Creating
        # the unused 4th block would leave parameters without gradients and
        # break DDP ("Expected to have finished reduction ...").
        self.fusion_blocks = nn.ModuleList([
            FeatureFusionBlock(channels, act_cfg, norm_cfg)
            for _ in range(num_fusion_blocks)
        ])
        # the first block has no skip connection
        self.fusion_blocks[0].res_conv_unit1 = None
        self.project = ConvModule(
            channels, channels, 3, padding=1, norm_cfg=norm_cfg)

    def forward(self, inputs: Sequence[Tensor]) -> Tensor:
        """Forward.

        Args:
            inputs (Sequence[Tensor]): Four ViT feature maps of shape
                (B, C, H, W) at stride ``patch_size``.

        Returns:
            Tensor: Dense feature map of shape (B, channels, H*ps/s, W*ps/s).
        """
        assert len(inputs) == 4
        h, w = inputs[0].shape[-2:]
        x = self.reassemble_blocks(inputs)
        x = [self.convs[i](feat) for i, feat in enumerate(x)]

        out = self.fusion_blocks[0](x[-1])
        for i in range(1, self.num_fusion_blocks):
            out = self.fusion_blocks[i](out, x[-(i + 1)])
        out = self.project(out)

        if self.out_stride:
            size = (h * self.patch_size // self.out_stride,
                    w * self.patch_size // self.out_stride)
            if out.shape[-2:] != size:
                out = F.interpolate(
                    out, size=size, mode='bilinear', align_corners=False)
        return out
