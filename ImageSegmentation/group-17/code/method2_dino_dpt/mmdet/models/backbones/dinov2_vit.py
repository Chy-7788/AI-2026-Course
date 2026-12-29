# Copyright (c) OpenMMLab. All rights reserved.
"""DINOv2 ViT backbone for MMDetection.

A minimal, dependency-free re-implementation of
`facebookresearch/dinov2 <https://github.com/facebookresearch/dinov2>`_.
Parameter names intentionally mirror the official checkpoints so that
``dinov2_vitb14_pretrain.pth`` can be loaded without key renaming; the only
special case is ``pos_embed`` whose spatial grid is interpolated on the fly
(the official checkpoint is 37x37 for 518x518 input).

Example
-------
>>> backbone = DINOv2ViT(arch='vit_base_patch14', out_indices=(2, 5, 8, 11))
>>> feats = backbone(torch.randn(2, 3, 1036, 1036))
>>> [tuple(f.shape) for f in feats]
[(2, 768, 74, 74), (2, 768, 74, 74), (2, 768, 74, 74), (2, 768, 74, 74)]
"""
import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule

from mmdet.registry import MODELS

__all__ = ['DINOv2ViT']


class PatchEmbed(nn.Module):
    """Image to patch embedding, implemented with a strided convolution."""

    def __init__(self, img_size: int = 224, patch_size: int = 14,
                 in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N, C)
        return self.proj(x).flatten(2).transpose(1, 2)


class LayerScale(nn.Module):
    """Layer scale as used in DINOv2 (parameter name: ``gamma``)."""

    def __init__(self, dim: int, init_values: float = 1.0) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class MemEffAttention(nn.Module):
    """Multi-head self attention backed by ``F.scaled_dot_product_attention``."""

    def __init__(self, dim: int, num_heads: int = 12,
                 qkv_bias: bool = True, proj_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Mlp(nn.Module):

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer block with layer scale."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, proj_bias: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MemEffAttention(dim, num_heads, qkv_bias, proj_bias)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


@MODELS.register_module()
class DINOv2ViT(BaseModule):
    """DINOv2 vision transformer backbone.

    Args:
        arch (str): One of ``vit_small_patch14``, ``vit_base_patch14``,
            ``vit_large_patch14``.
        out_indices (Sequence[int]): Block indices whose outputs are returned.
            Defaults to ``(2, 5, 8, 11)``, matching DPT.
        frozen (bool): Whether to freeze all parameters. Defaults to False.
        init_cfg: Standard mmengine init config. When a ``Pretrained``
            checkpoint is given the official DINOv2 weights can be used
            directly.
    """

    ARCHS = {
        'vit_small_patch14': dict(embed_dim=384, depth=12, num_heads=6),
        'vit_base_patch14': dict(embed_dim=768, depth=12, num_heads=12),
        'vit_large_patch14': dict(embed_dim=1024, depth=24, num_heads=16),
    }

    def __init__(self,
                 arch: str = 'vit_base_patch14',
                 patch_size: int = 14,
                 in_chans: int = 3,
                 out_indices: Sequence[int] = (2, 5, 8, 11),
                 frozen: bool = False,
                 unfreeze_last: int = 0,
                 init_cfg=None) -> None:
        super().__init__(init_cfg=init_cfg)
        assert arch in self.ARCHS, f'Unknown arch {arch!r}'
        cfg = self.ARCHS[arch]
        self.arch = arch
        self.embed_dim = cfg['embed_dim']
        self.depth = cfg['depth']
        self.num_heads = cfg['num_heads']
        self.patch_size = patch_size
        self.out_indices = tuple(out_indices)
        assert max(self.out_indices) < self.depth

        self.patch_embed = PatchEmbed(
            img_size=518, patch_size=patch_size, in_chans=in_chans,
            embed_dim=self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, self.embed_dim))
        self.blocks = nn.ModuleList([
            Block(self.embed_dim, self.num_heads) for _ in range(self.depth)
        ])
        self.norm = nn.LayerNorm(self.embed_dim)

        self.frozen = frozen
        self.unfreeze_last = unfreeze_last
        self._apply_freeze()

    # ------------------------------------------------------------------ utils
    def _apply_freeze(self) -> None:
        """Freeze all parameters, optionally keeping the last N blocks
        (and the final norm) trainable."""
        if self.frozen:
            for p in self.parameters():
                p.requires_grad = False
        elif self.unfreeze_last > 0:
            for p in self.parameters():
                p.requires_grad = False
            for blk in self.blocks[-self.unfreeze_last:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.norm.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen or self.unfreeze_last > 0:
            # keep the freeze policy stable across ``.train()`` calls
            self._apply_freeze()
        return self

    @staticmethod
    def _interpolate_pos_encoding(pos_embed: torch.Tensor,
                                  num_patches: int) -> torch.Tensor:
        """Bicubic interpolation of the positional embedding to a new grid."""
        cls_pos = pos_embed[:, :1]
        patch_pos = pos_embed[:, 1:]
        dim = pos_embed.shape[-1]
        old = int(math.sqrt(patch_pos.shape[1]))
        new = int(math.sqrt(num_patches))
        if old == new:
            return pos_embed
        patch_pos = patch_pos.reshape(1, old, old, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos, size=(new, new), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, new * new, dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                              strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + 'pos_embed'
        if key in state_dict:
            pos = state_dict[key]
            num_patches = self.pos_embed.shape[1] - 1
            if pos.shape[1] != num_patches + 1:
                state_dict[key] = self._interpolate_pos_encoding(
                    pos, num_patches)
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                      strict, missing_keys,
                                      unexpected_keys, error_msgs)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Forward and return the selected intermediate feature maps.

        Args:
            x (Tensor): Input images of shape (B, 3, H, W). ``H`` and ``W``
                should be divisible by ``patch_size``.

        Returns:
            tuple[Tensor]: Feature maps of shape (B, C, H/p, W/p).
        """
        B = x.shape[0]
        x = self.patch_embed(x)
        num_patches = x.shape[1]
        pos_embed = self.pos_embed
        if pos_embed.shape[1] - 1 != num_patches:
            pos_embed = self._interpolate_pos_encoding(pos_embed, num_patches)
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + pos_embed

        outs: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                outs.append(self.norm(x))

        h = w = int(math.sqrt(x.shape[1] - 1))
        feats = []
        for feat in outs:
            feat = feat[:, 1:]                      # drop cls token
            feat = feat.transpose(1, 2).reshape(B, self.embed_dim, h, w)
            feats.append(feat)
        return tuple(feats)
