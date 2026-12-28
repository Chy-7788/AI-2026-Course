# -*- coding: utf-8 -*-
# E7 + 激进版掩码损失：BCE 与 Dice 都按面积加权（历史实验 E10/E11 用）。
#
# 注意：这里的"面积"来自 28x28 mask_target，实际是形状填充率，
# 与小目标大小基本无关 —— 这是早期实现的缺陷，最终版改用
# AreaWeightMaskHead 按 GT 掩码面积加权。此处保留以复现 E10/E11。
#
# 依赖：
#   cp depth/bce_dice_area_loss.py <mmdet>/mmdet/models/losses/
#   并注册：echo "from .bce_dice_area_loss import BCEDiceAreaLoss" >> __init__.py
#
# 对照：E7（纯 BCE）ep4 = AP 0.672 / APs 0.347；最终 0.717 / 0.428
_base_ = './mask-rcnn_swin-t_rgbd_hha_bcedice_area_component.py'

model = dict(
    roi_head=dict(
        mask_head=dict(
            loss_mask=dict(
                bce_weight=1.0,
                dice_weight=1.0,
                area_power=1.0,
                area_clip=(0.1, 8.0),
                area_on='both',
                loss_weight=1.0))))
