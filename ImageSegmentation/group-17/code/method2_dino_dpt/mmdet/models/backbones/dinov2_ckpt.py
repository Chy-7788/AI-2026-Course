# Copyright (c) OpenMMLab. All rights reserved.
"""Gradient-checkpointed DINOv2 backbones (memory saving for high resolution).

Identical maths to ``DINOv2ViT`` / ``DINOv2DualViT``; each transformer block is
wrapped in ``torch.utils.checkpoint`` so its activations are recomputed in the
backward pass instead of being kept.  Roughly halves the ViT activation
memory at the cost of ~25-30% extra compute.

Only used when a config explicitly selects these classes.
"""
import math
from typing import List, Tuple

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from mmdet.registry import MODELS
from .dinov2_dual_vit import DINOv2DualViT
from .dinov2_vit import DINOv2ViT

__all__ = ['DINOv2ViTCkpt', 'DINOv2DualViTCkpt']


@MODELS.register_module()
class DINOv2ViTCkpt(DINOv2ViT):

    def forward(self, x: Tensor) -> Tuple[Tensor, ...]:
        b = x.shape[0]
        x = self.patch_embed(x)
        num_patches = x.shape[1]
        pos_embed = self.pos_embed
        if pos_embed.shape[1] - 1 != num_patches:
            pos_embed = self._interpolate_pos_encoding(pos_embed, num_patches)
        cls_token = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_token, x], dim=1) + pos_embed

        outs: List[Tensor] = []
        for i, blk in enumerate(self.blocks):
            x = checkpoint(blk, x, use_reentrant=False)
            if i in self.out_indices:
                outs.append(self.norm(x))

        h = w = int(math.sqrt(x.shape[1] - 1))
        feats = []
        for feat in outs:
            feat = feat[:, 1:].transpose(1, 2).reshape(
                b, self.embed_dim, h, w)
            feats.append(feat)
        return tuple(feats)


@MODELS.register_module()
class DINOv2DualViTCkpt(DINOv2DualViT):

    def forward(self, x: Tensor) -> Tuple[Tensor, ...]:
        assert x.shape[1] >= 4, \
            f'DINOv2DualViTCkpt expects 4 input channels, got {x.shape[1]}'
        rgb = x[:, :3]
        depth = x[:, 3:4].expand(-1, 3, -1, -1)
        b = x.shape[0]

        rgb_tokens = self.patch_embed(rgb)
        depth_tokens = self.patch_embed(depth)

        num_patches = rgb_tokens.shape[1]
        pos_embed = self.pos_embed
        if pos_embed.shape[1] - 1 != num_patches:
            pos_embed = self._interpolate_pos_encoding(pos_embed, num_patches)
        cls_token = self.cls_token.expand(b, -1, -1)
        x_rgb = torch.cat([cls_token, rgb_tokens], dim=1) + pos_embed
        x_dep = torch.cat([cls_token, depth_tokens], dim=1) + pos_embed

        outs: List[Tensor] = []
        for i, blk in enumerate(self.blocks):
            x_rgb = checkpoint(blk, x_rgb, use_reentrant=False)
            x_dep = checkpoint(blk, x_dep, use_reentrant=False)
            if i in self.out_indices:
                feat = self.norm(x_rgb) + self.norm(x_dep)
                if self.depth_alpha is not None:
                    feat = self.norm(x_rgb) + self.depth_alpha * self.norm(x_dep)
                outs.append(feat)

        h = w = int(math.sqrt(x_rgb.shape[1] - 1))
        feats = []
        for feat in outs:
            feat = feat[:, 1:].transpose(1, 2).reshape(
                b, self.embed_dim, h, w)
            feats.append(feat)
        return tuple(feats)
