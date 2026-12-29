# Copyright (c) OpenMMLab. All rights reserved.
"""Area-weighted BCE + Dice loss for the FCN mask head (v4).

Why
---
``FCNMaskHead`` defaults to a plain cross entropy (``use_mask=True``), i.e. a
per-pixel binary CE on the foreground channel.  For this dataset the median
small mask is ~24 px, so a 28x28 mask target is ~3% foreground: the loss is
dominated by background and the model learns slightly shrunken / blurred
masks.  Two changes help:

1. **Dice term** -- directly optimises the overlap that COCO mask IoU
   measures, and is insensitive to the foreground/background ratio.
2. **Area weighting** -- per-instance losses are re-weighted by
   ``(mean_area / area) ** area_power`` (clipped and renormalised), so tiny
   / heavily occluded instances are not drowned by large ones.  The metric
   only counts small objects, so this aligns the gradient with the metric.

The call signature matches ``FCNMaskHead.loss_mask(pred, target, label)``:

* ``pred``   (N, C, 2h, 2w) logits
* ``target`` (N, 2h, 2w)    binary float mask
* ``label``  (N,)           class index of the foreground channel
"""
import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS

__all__ = ['MaskCEDiceLoss']


@MODELS.register_module()
class MaskCEDiceLoss(BaseModule):
    """BCE + Dice on the foreground mask channel, area-weighted.

    Args:
        ce_weight (float): Weight of the binary CE term.
        dice_weight (float): Weight of the Dice term.
        area_power (float): Exponent of the area weighting. 0 disables it.
        weight_clip (tuple): Clamp range of the per-instance weight before
            renormalisation, to avoid a few degenerate masks dominating.
        eps (float): Numerical epsilon for Dice.
        loss_weight (float): Overall loss weight.
    """

    def __init__(self,
                 ce_weight: float = 1.0,
                 dice_weight: float = 1.0,
                 area_power: float = 0.5,
                 weight_clip: tuple = (0.5, 4.0),
                 eps: float = 1e-6,
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.area_power = area_power
        self.weight_clip = weight_clip
        self.eps = eps
        self.loss_weight = loss_weight

    def forward(self,
                pred: Tensor,
                target: Tensor,
                label: Tensor,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs) -> Tensor:
        n, c, h, w = pred.shape
        idx = label.view(n, 1, 1, 1).expand(n, 1, h, w)
        fg = pred.gather(1, idx).squeeze(1)          # (N, h, w) foreground logits
        y = target.float()

        # per-instance binary CE
        ce = F.binary_cross_entropy_with_logits(
            fg, y, reduction='none').mean(dim=(1, 2))       # (N,)

        # per-instance soft Dice
        p = fg.sigmoid()
        area = y.sum(dim=(1, 2))
        inter = (p * y).sum(dim=(1, 2))
        dice = 1.0 - (2.0 * inter + self.eps) / (
            p.sum(dim=(1, 2)) + area + self.eps)            # (N,)

        if self.area_power > 0 and n > 1:
            inst_w = (area.clamp(min=1.0).mean() /
                      area.clamp(min=1.0)).pow(self.area_power)
            inst_w = inst_w.clamp(*self.weight_clip)
            inst_w = inst_w / inst_w.mean().clamp(min=self.eps)
        else:
            inst_w = torch.ones_like(ce)

        loss = (self.ce_weight * (inst_w * ce).mean() +
                self.dice_weight * (inst_w * dice).mean())
        return loss * self.loss_weight
