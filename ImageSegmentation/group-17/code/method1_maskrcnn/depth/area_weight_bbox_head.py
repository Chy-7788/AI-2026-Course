# -*- coding: utf-8 -*-
"""让小目标实例在 cls / bbox 损失中占固定份额（可选，最终版未启用）。

mmdet 的 BBoxHead.loss 原生接受 label_weights (N,) 与 bbox_weights (N,4)，
按 RoI 框面积算出实例权重后乘进去即可：
    k = rho * (N - n_small) / ((1 - rho) * n_small)

放置：
    cp area_weight_bbox_head.py <mmdet>/mmdet/models/roi_heads/bbox_heads/
    echo "from .area_weight_bbox_head import AreaWeightBBoxHead" >> \
         <mmdet>/mmdet/models/roi_heads/bbox_heads/__init__.py
"""
from typing import Optional

import torch
from torch import Tensor

from mmdet.registry import MODELS

from .bbox_head import ConvFCBBoxHead


@MODELS.register_module()
class AreaWeightBBoxHead(ConvFCBBoxHead):
    """在 cls / bbox 损失中给小目标实例固定份额的 BBoxHead。"""

    def __init__(self,
                 small_area_thr: float = 1024.0,
                 small_share: float = 0.5,
                 small_weight: float = 12.0,
                 area_scale: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.small_area_thr = float(small_area_thr)
        self.small_share = float(small_share)
        self.small_weight = float(small_weight)
        self.area_scale = float(area_scale)

    def loss(self,
             cls_score: Tensor,
             bbox_pred: Tensor,
             rois: Tensor,
             labels: Tensor,
             label_weights: Tensor,
             bbox_targets: Tensor,
             bbox_weights: Tensor,
             reduction_override: Optional[str] = None) -> dict:
        pos = labels > 0
        if bool(pos.any()) and 0 < self.small_share < 1:
            area = (rois[:, 3] - rois[:, 1]).clamp(min=0) * \
                   (rois[:, 4] - rois[:, 2]).clamp(min=0) * self.area_scale
            small = pos & (area < self.small_area_thr)
            n_s = float(small.sum())
            n_all = float(labels.numel())
            if n_s > 0 and n_all > n_s:
                k = self.small_share * (n_all - n_s) / \
                    ((1 - self.small_share) * n_s)
                k = min(k, self.small_weight)
                w = torch.ones_like(labels, dtype=cls_score.dtype)
                w[small] = k
                label_weights = label_weights * w
                bbox_weights = bbox_weights * w.unsqueeze(-1)

        return super().loss(cls_score, bbox_pred, rois, labels,
                            label_weights, bbox_targets, bbox_weights,
                            reduction_override)
