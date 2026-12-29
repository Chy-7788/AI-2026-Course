# Copyright (c) OpenMMLab. All rights reserved.
"""Depth-Anything-V2 DPT head, kept structurally identical to the original.

Reference: ``depth_anything_v2/dpt.py`` + ``depth_anything_v2/util/blocks.py``
(Lihe Yang et al., Apache-2.0).

The fusion trunk (``projects`` / ``resize_layers`` / ``scratch.layer{1..4}_rn``
/ ``scratch.refinenet{1..4}`` / ``scratch.output_conv1``) is reproduced 1:1 so
the official ``depth_head.*`` weights can be loaded without renaming.

The only removal is ``scratch.output_conv2`` -- the 1-channel depth regression
head, which is meaningless for instance segmentation.  ``output_conv1`` (the
last fused dense feature) is returned instead, optionally resampled to a fixed
output stride for the mask RoI extractor.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule

from mmdet.registry import MODELS

__all__ = ['DPTHeadV2']


def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape
    if expand:
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        out_shape4 = out_shape * 8
    scratch.layer1_rn = nn.Conv2d(
        in_shape[0], out_shape1, 3, 1, 1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(
        in_shape[1], out_shape2, 3, 1, 1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(
        in_shape[2], out_shape3, 3, 1, 1, bias=False, groups=groups)
    scratch.layer4_rn = nn.Conv2d(
        in_shape[3], out_shape4, 3, 1, 1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):

    def __init__(self, features, activation, bn=False):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        if bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):

    def __init__(self, features, activation, deconv=False, bn=False,
                 expand=False, align_corners=True, size=None):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, 1, 1, 0, bias=True)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)
        self.size = size

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        if (size is None) and (self.size is None):
            modifier = dict(scale_factor=2)
        elif size is None:
            modifier = dict(size=self.size)
        else:
            modifier = dict(size=size)
        output = F.interpolate(
            output, **modifier, mode='bilinear',
            align_corners=self.align_corners)
        return self.out_conv(output)


@MODELS.register_module()
class DPTHeadV2(BaseModule):
    """DA-V2 DPT head (fusion trunk only).

    Args:
        in_channels (int): ViT embed dim (768 for ViT-B).
        features (int): fusion width (128 for the ViT-B release).
        out_channels (Sequence[int]): per-layer projection widths,
            ``[96, 192, 384, 768]`` for the ViT-B release.
        use_bn (bool): DA-V2 default is False.
        out_stride (int | None): resample the fused feature to this stride
            w.r.t. the input image. ``None`` keeps the native stride
            (~1.75 for patch 14), 2 is a good memory/quality trade-off.
    """

    def __init__(self,
                 in_channels: int = 768,
                 features: int = 128,
                 out_channels=(96, 192, 384, 768),
                 use_bn: bool = False,
                 out_stride=2,
                 norm_cfg=dict(type='GN', num_groups=32),
                 frozen: bool = False):
        super().__init__()
        self.out_stride = out_stride
        self.frozen = frozen
        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, oc, 1, 1, 0) for oc in out_channels
        ])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4, 0),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2, 0),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1),
        ])
        self.scratch = _make_scratch(out_channels, features, groups=1,
                                     expand=False)
        act = nn.ReLU(False)
        for i in range(1, 5):
            self.scratch.add_module(f'refinenet{i}',
                                    FeatureFusionBlock(features, act,
                                                       bn=use_bn))
        self.scratch.output_conv1 = nn.Conv2d(
            features, features // 2, 3, 1, 1)

        # Adapter normalisation (NOT part of the DA-V2 release): the original
        # head feeds output_conv2 (depth regression) and keeps unnormalised
        # features (std ~13 on our data), which destabilises a randomly
        # initialised mask head.  GN brings the scale back to ~1.
        self.feat_norm = None
        if norm_cfg is not None:
            self.feat_norm = build_norm_layer(norm_cfg, features // 2)[1]

        if frozen:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, inputs):
        """Args: 4 feature maps (B, C, H, W) at stride ``patch_size``."""
        assert len(inputs) == 4
        out = []
        for i, x in enumerate(inputs):
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            out.append(x)

        layer_1_rn = self.scratch.layer1_rn(out[0])
        layer_2_rn = self.scratch.layer2_rn(out[1])
        layer_3_rn = self.scratch.layer3_rn(out[2])
        layer_4_rn = self.scratch.layer4_rn(out[3])

        path_4 = self.scratch.refinenet4(layer_4_rn,
                                         size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn,
                                         size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn,
                                         size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)

        out = self.scratch.output_conv1(path_1)
        if self.feat_norm is not None:
            out = self.feat_norm(out)
        if self.out_stride:
            h = inputs[0].shape[-2] * 14 // self.out_stride
            w = inputs[0].shape[-1] * 14 // self.out_stride
            if out.shape[-2:] != (h, w):
                out = F.interpolate(out, size=(h, w), mode='bilinear',
                                    align_corners=False)
        return out
