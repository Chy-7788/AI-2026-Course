# -*- coding: utf-8 -*-
"""按"实例真实面积"给小目标加权掩码损失（最终版）。

要点
----
1. 面积取 **GT 掩码的像素数**（masks.areas），换算回 1024 尺度：
       area = mask_pixels * area_scale,  area_scale = (1024 / train_res)^2
   注意：不能取 28x28 mask_target 的面积（那 ≈ 形状填充率，与大小无关）。
2. 小目标判定 area < small_area_thr（默认 1024 = COCO small）。
3. 权重按"目标份额"反解：
       k = rho * n_large / ((1 - rho) * n_small),  k <= small_weight
   小目标 w = k，其余 w = 1 → 小目标精确占 mask loss 的 rho。
4. 无小目标/全小目标时退化为 uniform；权重统一 float32（AMP 安全）。

放置：
    cp area_weight_mask_head.py <mmdet>/mmdet/models/roi_heads/mask_heads/
    echo "from .area_weight_mask_head import AreaWeightMaskHead" >> \
         <mmdet>/mmdet/models/roi_heads/mask_heads/__init__.py
"""
from typing import Any, List

import numpy as np
import torch

from mmdet.registry import MODELS
from mmdet.structures.bbox import get_box_tensor

from .fcn_mask_head import FCNMaskHead


@MODELS.register_module()
class AreaWeightMaskHead(FCNMaskHead):
    """按实例真实面积加权的 FCN mask head。"""

    def __init__(self,
                 small_area_thr: float = 1024.0,
                 small_weight: float = 4.0,
                 area_power: float = 0.5,
                 area_scale: float = 1.0,
                 small_share: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.small_area_thr = float(small_area_thr)
        self.small_weight = float(small_weight)
        self.area_power = float(area_power)
        self.area_scale = float(area_scale)
        self.small_share = float(small_share)

    # ------------------------------------------------------------------ #
    def _instance_weights(self, sampling_results, batch_gt_instances):
        """用 GT 掩码的真实面积（换算到 1024 尺度）给小目标分配权重。"""
        areas = []
        for res, gt in zip(sampling_results, batch_gt_instances):
            idx = res.pos_assigned_gt_inds
            if idx.numel() == 0:
                continue
            masks = gt.masks
            if masks is None:
                # 兜底：没有掩码时退回框面积
                boxes = get_box_tensor(gt.bboxes).float()
                a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            else:
                # masks.areas 是 numpy uint64，torch 不支持，先转 float32
                a = torch.as_tensor(
                    np.asarray(masks.areas, dtype=np.float32),
                    device=idx.device).reshape(-1)
            areas.append(a[idx])
        if not areas:
            return None

        area = torch.cat(areas) * self.area_scale        # 换算到 1024 尺度
        small = area < self.small_area_thr

        # 模式 A：按目标份额反解权重
        if self.small_share > 0:
            n_s = float(small.sum())
            n_l = float((~small).sum())
            if n_s > 0 and n_l > 0 and self.small_share < 1:
                k = self.small_share * n_l / \
                    ((1 - self.small_share) * n_s)
                k = min(k, self.small_weight)
                w = torch.where(small, torch.full_like(area, k),
                                torch.ones_like(area))
                return w.float()

        # 模式 B：按面积幂次加权
        if self.area_power > 0:
            w = (self.small_area_thr / area.clamp(min=1.0)).pow(
                self.area_power)
        else:
            w = torch.full_like(area, self.small_weight)
        w = torch.where(small, w, torch.ones_like(w))
        return w.clamp(max=self.small_weight).float()

    # ------------------------------------------------------------------ #
    def loss_and_target(self,
                        mask_preds: torch.Tensor,
                        sampling_results: List[Any],
                        batch_gt_instances,
                        rcnn_train_cfg) -> dict:
        mask_targets = self.get_targets(
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=rcnn_train_cfg)

        loss = dict()
        if mask_preds.size(0) == 0:
            loss_mask = mask_preds.sum()
        else:
            weights = self._instance_weights(sampling_results,
                                             batch_gt_instances)
            loss_mask = self.loss_mask(mask_preds, mask_targets, weights)
        loss['loss_mask'] = loss_mask
        return dict(loss_mask=loss, mask_targets=mask_targets)
