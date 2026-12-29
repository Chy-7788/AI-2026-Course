# Copyright (c) OpenMMLab. All rights reserved.
"""Dual-stream DINOv2 with additive RGB + depth fusion.

The depth map is normalised into the same value space as the RGB image,
replicated to three channels and fed through the **same** ``patch_embed`` and
transformer blocks as the RGB stream.  At every tapped layer the two streams
are normalised and summed:

    feat_i = norm(rgb_i) + norm(depth_i)

There is no extra parameter at all: the module only runs the pretrained ViT
twice.  With a frozen backbone the depth branch is a fixed feature extractor;
once the last blocks are unfrozen (stage-1) they adapt to both streams.

Parameter names are identical to :class:`DINOv2ViT`, so ``init_all.pth`` loads
unchanged.
"""
import math

import torch

from mmdet.registry import MODELS
from .dinov2_vit import DINOv2ViT

__all__ = ['DINOv2DualViT']


@MODELS.register_module()
class DINOv2DualViT(DINOv2ViT):
    """RGB + depth dual-stream DINOv2, features added.

    Args:
        arch (str): DINOv2 architecture name.
        out_indices (Sequence[int]): Block indices to tap.
        frozen (bool): Freeze the shared transformer blocks.
        unfreeze_last (int): Keep the last N blocks trainable when frozen.
        depth_alpha (float | None): Optional fixed scale applied to the depth
            features before adding (``None`` means a plain 1:1 sum).
        init_cfg: Standard mmengine init config.
    """

    def __init__(self,
                 arch: str = 'vit_base_patch14',
                 out_indices=(2, 5, 8, 11),
                 frozen: bool = False,
                 unfreeze_last: int = 0,
                 depth_alpha=None,
                 init_cfg=None) -> None:
        super().__init__(
            arch=arch,
            patch_size=14,
            in_chans=3,
            out_indices=out_indices,
            frozen=frozen,
            unfreeze_last=unfreeze_last,
            init_cfg=init_cfg)
        self.depth_alpha = depth_alpha

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor):
        """Forward.

        Args:
            x (Tensor): (B, 4, H, W). Channels 0-2 are the normalised RGB
                image (BGR already swapped by the data preprocessor), channel
                3 is the normalised depth.

        Returns:
            tuple[Tensor]: four feature maps, ``rgb + depth``.
        """
        assert x.shape[1] >= 4, \
            f'DINOv2DualViT expects 4 input channels, got {x.shape[1]}'
        rgb = x[:, :3]
        depth = x[:, 3:4].expand(-1, 3, -1, -1)   # depth as a gray image
        B = x.shape[0]

        rgb_tokens = self.patch_embed(rgb)
        depth_tokens = self.patch_embed(depth)

        num_patches = rgb_tokens.shape[1]
        pos_embed = self.pos_embed
        if pos_embed.shape[1] - 1 != num_patches:
            pos_embed = self._interpolate_pos_encoding(pos_embed,
                                                       num_patches)
        cls_token = self.cls_token.expand(B, -1, -1)
        x_rgb = torch.cat([cls_token, rgb_tokens], dim=1) + pos_embed
        x_dep = torch.cat([cls_token, depth_tokens], dim=1) + pos_embed

        outs = []
        for i, blk in enumerate(self.blocks):
            x_rgb = blk(x_rgb)
            x_dep = blk(x_dep)
            if i in self.out_indices:
                feat = self.norm(x_rgb) + self.norm(x_dep)
                if self.depth_alpha is not None:
                    feat = self.norm(x_rgb) + self.depth_alpha * self.norm(x_dep)
                outs.append(feat)

        h = w = int(math.sqrt(x_rgb.shape[1] - 1))
        feats = []
        for feat in outs:
            feat = feat[:, 1:]
            feat = feat.transpose(1, 2).reshape(B, self.embed_dim, h, w)
            feats.append(feat)
        return tuple(feats)
