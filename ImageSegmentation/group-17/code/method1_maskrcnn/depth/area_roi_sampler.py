# -*- coding: utf-8 -*-
"""面积加权的 RoI 采样器（针对小目标，mmdet 3.x 接口）。

Mask R-CNN 每张图从 ~1000 个 proposal 里抽 512 个 RoI（25% 正样本），
cls / bbox / mask 三个头都在这 512 个上算 loss。默认均匀采样，
小目标只占实例的 ~11%，在正样本里占比更低。

本采样器只改"正样本里挑谁"：
    对每个正样本，取其匹配 GT 的面积 a_i，
        w_i = clamp( (mean(a) / a_i) ** area_power , lo, hi )
    按 w_i 无放回加权抽样；负样本、总数、正负比例完全沿用 RandomSampler。

注意（mmdet 版本差异）：
    - 采样器注册在 TASK_UTILS，不是 BBOX_SAMPLERS；
    - 文件放在 mmdet/models/task_modules/samplers/，不是 roi_heads/samplers/；
    - sample() 的接口是 (assign_result, pred_instances, gt_instances)，
      不是 (assign_result, bboxes, gt_bboxes)；
    - 配置写在 model.train_cfg.rcnn.sampler，不是 roi_head.bbox_sampler。

放置：
    cp area_roi_sampler.py <mmdet>/mmdet/models/task_modules/samplers/
    echo "from .area_roi_sampler import AreaWeightedSampler" >> \
         <mmdet>/mmdet/models/task_modules/samplers/__init__.py
"""
import torch

from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import get_box_tensor

from .random_sampler import RandomSampler


def _box_areas(boxes):
    """兼容 BaseBoxes 与普通 tensor 的 (N,4) 框，返回 (N,) 面积。"""
    if hasattr(boxes, 'areas'):
        return boxes.areas()
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


@TASK_UTILS.register_module()
class AreaWeightedSampler(RandomSampler):
    """按匹配 GT 的面积加权抽取正样本 RoI。"""

    def __init__(self,
                 num=512,
                 pos_fraction=0.25,
                 area_power=0.5,
                 area_clip=(0.25, 4.0),
                 **kwargs):
        super().__init__(num=num, pos_fraction=pos_fraction, **kwargs)
        self.area_power = float(area_power)
        self.area_clip = (float(area_clip[0]), float(area_clip[1]))
        self._gt_bboxes = None

    # ---------------------------------------------------------------- #
    def sample(self, assign_result, pred_instances, gt_instances, **kwargs):
        # mmdet 3.x 接口：(assign_result, pred_instances, gt_instances)
        # 把 GT 框暂存给 _sample_pos 用
        self._gt_bboxes = get_box_tensor(gt_instances.bboxes)
        try:
            return super().sample(assign_result, pred_instances,
                                  gt_instances, **kwargs)
        finally:
            self._gt_bboxes = None

    # ---------------------------------------------------------------- #
    def _sample_pos(self, assign_result, num_expected, **kwargs):
        pos_inds = torch.nonzero(
            assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()

        # 正样本不够 / 拿不到 GT → 退化为均匀采样
        if num_expected >= len(pos_inds) or self._gt_bboxes is None:
            if num_expected < len(pos_inds):
                pos_inds = pos_inds[
                    torch.randperm(len(pos_inds))[:num_expected]]
            return pos_inds

        gt_inds = assign_result.gt_inds[pos_inds] - 1        # 0-based
        areas = _box_areas(self._gt_bboxes).to(pos_inds.device)
        a = areas[gt_inds].clamp(min=1.0)

        w = ((a.mean() / a) ** self.area_power).clamp(
            self.area_clip[0], self.area_clip[1])

        sel = torch.multinomial(w, num_expected, replacement=False)
        return pos_inds[sel]
