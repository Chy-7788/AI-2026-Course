# -*- coding: utf-8 -*-
"""BCE + Dice 掩码损失，支持逐实例权重（最终版，与服务器部署一致）。

两条加权来源（可叠加）：
1. **内部面积加权**：用传进来的 28x28 mask_target 面积做 (mean/area)^p —— 
   注意这个面积≈形状填充率，与物体大小基本无关（是我们早期踩的坑），
   默认 area_power=0.0 即关闭；E10 用的是 area_power=1.0 的历史配置。
2. **外部实例权重**：AreaWeightMaskHead 通过 `weight` 参数传入（按 GT 掩码面积算），
   是我们最终使用的路径。

公式：
    BCE_i  = mean_pixel(BCE)              # 28x28 像素平均
    Dice_i = 1 - (2Σp·g + eps) / (Σp + Σg + eps)
    w_i    = clamp((mean_a / a_i)^p, lo, hi) * weight_i
    L      = bce_weight * Σ w_i·BCE_i / Σ w_i
           + dice_weight * (Σ w_i·Dice_i / Σ w_i  或  mean_i Dice_i)

放置：
    cp bce_dice_area_loss.py <mmdet>/mmdet/models/losses/
    echo "from .bce_dice_area_loss import BCEDiceAreaLoss" >> \
         <mmdet>/mmdet/models/losses/__init__.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS


@MODELS.register_module()
class BCEDiceAreaLoss(nn.Module):
    """BCE + Dice，支持内部面积加权与外部逐实例权重。"""

    def __init__(self,
                 bce_weight=1.0,
                 dice_weight=1.0,
                 area_power=0.0,
                 area_clip=(0.25, 4.0),
                 area_on='bce',
                 weight_dice=False,
                 loss_weight=1.0,
                 eps=1e-3,
                 **kwargs):          # 吞掉父配置合并来的 use_mask 等参数
        super().__init__()
        assert area_on in ('bce', 'both', 'none'), area_on
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.area_power = float(area_power)
        self.area_clip = (float(area_clip[0]), float(area_clip[1]))
        self.area_on = area_on
        self.weight_dice = bool(weight_dice)
        self.loss_weight = float(loss_weight)
        self.eps = float(eps)

    def forward(self, pred, target, weight=None,
                avg_factor=None, reduction_override=None):
        """pred: (N,1,H,W) logits | target: (N,H,W) | weight: (N,) 可为 None。"""
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        # AMP 下 pred 可能是 half，统一到 float32 避免混合精度 dtype 冲突
        pred = pred.float()
        target = target.float()
        if pred.numel() == 0:
            return pred.sum() * 0.0

        n = pred.shape[0]
        pred_f = pred.reshape(n, -1)
        gt_f = target.reshape(n, -1)

        # ---- 权重：内部面积幂次 + 外部 head 传入 ----
        area = gt_f.sum(1).clamp(min=1.0)
        w = ((area.mean() / area) ** self.area_power).clamp(
            self.area_clip[0], self.area_clip[1])
        has_w = False
        if weight is not None and float(weight.abs().sum()) > 0:
            w = w * weight.to(w.dtype).reshape(-1)
            has_w = True
        else:
            has_w = bool(self.area_power != 0)
        w_sum = w.sum().clamp(min=self.eps)

        loss = pred_f.new_zeros(())

        # ---- BCE ----
        if self.bce_weight != 0:
            bce_pix = F.binary_cross_entropy_with_logits(
                pred, target, reduction='none').reshape(n, -1)
            bce_i = bce_pix.mean(1)
            if self.area_on in ('bce', 'both') and has_w:
                loss = loss + self.bce_weight * (w * bce_i).sum() / w_sum
            else:
                loss = loss + self.bce_weight * bce_i.mean()

        # ---- Dice ----
        if self.dice_weight != 0:
            p = torch.sigmoid(pred).reshape(n, -1)
            inter = (p * gt_f).sum(1)
            dice_i = 1 - (2 * inter + self.eps) / (
                p.sum(1) + gt_f.sum(1) + self.eps)
            if self.area_on == 'both' or (self.weight_dice and has_w):
                loss = loss + self.dice_weight * (w * dice_i).sum() / w_sum
            else:
                loss = loss + self.dice_weight * dice_i.mean()

        return loss * self.loss_weight
