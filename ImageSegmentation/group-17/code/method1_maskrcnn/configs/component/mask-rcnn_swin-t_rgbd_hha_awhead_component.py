# -*- coding: utf-8 -*-
# E7 + 真面积小目标加权（GT 掩码面积，mask loss 占 50%），1024 分辨率。
#
# 这是 v2 loss 的 1024 版本，对应运行 swin_t_3x_hha_loss_v2：
#   val AP 0.726 / APs 0.479（ep24）
#
# 核心：
#   AreaWeightMaskHead 用 GT 掩码面积（masks.areas）判定小目标，
#   按目标份额反解权重 k = rho*n_large/((1-rho)*n_small)，rho=0.5。
#
# 依赖：
#   cp depth/area_weight_mask_head.py <mmdet>/mmdet/models/roi_heads/mask_heads/
#   cp depth/bce_dice_area_loss.py   <mmdet>/mmdet/models/losses/
#   并各自在 __init__.py 里注册 import。
#
# 对照：E10（错误面积口径）0.709 / 0.466
_base_ = './mask-rcnn_swin-t_rgbd_hha_bcedice_area_component.py'

model = dict(
    roi_head=dict(
        mask_head=dict(
            type='AreaWeightMaskHead',
            small_area_thr=1024.0,   # COCO small 阈值（1024 尺度）
            small_share=0.5,         # 小目标占 mask loss 的 50%
            small_weight=12.0,       # 权重上限，防止极端 batch 放大过头
            area_scale=1.0,          # 训练 1024：1.0；1536：0.444；2048：0.25
            loss_mask=dict(
                type='BCEDiceAreaLoss',
                bce_weight=1.0,
                dice_weight=1.0,
                area_power=0.0,      # 关闭 loss 内部的（无效）面积加权
                weight_dice=True,    # Dice 也乘同一份实例权重
                loss_weight=1.0))))
