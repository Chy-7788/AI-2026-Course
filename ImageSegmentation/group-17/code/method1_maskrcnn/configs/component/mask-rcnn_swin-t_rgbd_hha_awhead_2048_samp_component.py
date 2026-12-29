# -*- coding: utf-8 -*-
# v2 loss + 2048 + 面积加权 RoI 采样器（两处都偏向小目标）。
#
# 注意：mmdet 3.x 的 RoI 采样器在 train_cfg.rcnn.sampler（不是 roi_head.bbox_sampler），
#       且注册器是 TASK_UTILS，文件放在 mmdet/models/task_modules/samplers/。
#
# 叠加关系：
#   RoI 采样器 -> 更多小目标正样本进入 512 个 RoI（三个头共享）
#   mask loss  -> 这些小目标在掩码损失里占固定份额
# 两者叠加后小目标总份额约 0.65~0.7，因此把 small_share 从 0.5 降到 0.35。
#
# 依赖：
#   cp depth/area_roi_sampler.py <mmdet>/mmdet/models/task_modules/samplers/
#   echo "from .area_roi_sampler import AreaWeightedSampler" >> \
#        <mmdet>/mmdet/models/task_modules/samplers/__init__.py
#
# 对照：v2 @2048 无采样器 = 待测；v2 @1536 = 0.521
_base_ = './mask-rcnn_swin-t_rgbd_hha_awhead_2048_component.py'

model = dict(
    train_cfg=dict(
        rcnn=dict(
            sampler=dict(
                type='AreaWeightedSampler',
                num=512,
                pos_fraction=0.25,
                area_power=0.5,
                area_clip=(0.25, 4.0)))),
    roi_head=dict(
        mask_head=dict(
            small_share=0.35,
            small_weight=10.0)))
