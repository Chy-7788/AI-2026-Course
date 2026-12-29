# -*- coding: utf-8 -*-
# E7（双 Swin + DS/DC + HHA）的损失函数改进版：
#   掩码损失从 BCE 换成  BCE + Dice + 面积加权。
#
# 动机：
#   - 实测预测掩码面积只有 GT 的 75% → BCE 的逐像素偏置导致"画小"；
#   - Dice 直接优化区域重叠（≈IoU），对抗收缩；
#   - 面积加权让小实例梯度更大，偏向 APs。
#
# 依赖：
#   cp depth/bce_dice_area_loss.py <mmdet>/mmdet/models/losses/
#   echo "from .bce_dice_area_loss import BCEDiceAreaLoss" >> \
#        <mmdet>/mmdet/models/losses/__init__.py
#
# 训练：
#   bash tools/dist_train.sh \
#       configs/component/mask-rcnn_swin-t_rgbd_hha_bcedice_area_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/swin_t_dafusion_hha_bcedice_area \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_coco_dual.pth
#
# 对照：E7 原版 val AP 0.717 / APs 0.428
_base_ = './mask-rcnn_swin-t_rgbd_hha_component.py'

model = dict(
    roi_head=dict(
        mask_head=dict(
            loss_mask=dict(
                type='BCEDiceAreaLoss',
                bce_weight=1.0,
                dice_weight=1.0,       # 命令行设 0 → 退化为 BCE + 面积加权
                area_power=0.5,        # w = (mean_area / area)^0.5
                area_clip=(0.25, 4.0),
                loss_weight=1.0))))
