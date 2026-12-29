# -*- coding: utf-8 -*-
# ============================================================
#  最终版（best）：Swin-T(3x) + 2048 + 小目标掩码加权 + RoI 面积加权采样
#  结果：val AP 0.747 / APs 0.563（ep24，当前最好）
# ============================================================
#
#  组成：
#    backbone   Swin-T 双分支（RGB + HHA），DS/DC 双向变形交叉注意力融合
#    初始化     swin_t_dual_3x.pth（COCO ms-crop 3x 权重复制到两个分支）
#    分辨率     训练/推理 2048（掩码写回 1024，RLE size 1024x1024）
#    mask loss  AreaWeightMaskHead：GT 掩码面积判定小目标，小目标占 35%
#    RoI 采样   AreaWeightedSampler：正样本按面积加权
#
#  依赖模块（先拷入 mmdet 并注册）：
#    mmdet/models/roi_heads/mask_heads/area_weight_mask_head.py
#    mmdet/models/task_modules/samplers/area_roi_sampler.py
#    mmdet/models/losses/bce_dice_area_loss.py
#
#  训练：
#    bash tools/dist_train.sh \
#        configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py 8 \
#        --work-dir /mnt/afs/liuzhaoxu_/runs/final_swint_3x_2048_loss_roi \
#        --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_dual_3x.pth \
#                      cudnn_benchmark=True
#
#  推理（test 预测 -> CSV / JSON）：
#    bash tools/dist_test.sh \
#        configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py \
#        <ckpt> 8 --work-dir <out> \
#        --cfg-options test_evaluator.outfile_prefix=<out>/test
_base_ = './mask-rcnn_swin-t_rgbd_hha_awhead_2048_samp_component.py'
