# -*- coding: utf-8 -*-
# R101 + 4 通道深度输入（只扩 stem，不引入双流）。
# 与 R50 版唯一的差别是 backbone 深度，其余（数据管道、深度归一化、
# 24 epoch、lr、评测）完全继承。
#
# 权重：需要把 COCO Mask R-CNN R101 的 conv1 从 3 通道扩成 4 通道
#   python depth/expand_ckpt_4ch.py \
#       --src <mask_rcnn_r101_fpn_1x_coco-*.pth> \
#       --dst /mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r101_fpn_4ch.pth
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r101_fpn_d4_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r101_d4 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r101_fpn_4ch.pth
_base_ = './mask-rcnn_r50_fpn_d4_component.py'

model = dict(
    backbone=dict(
        type='ResNetDepthStem',   # 与 R50 版相同的类：解冻 stem，让第 4 通道能学
        depth=101,
    ),
    # neck 的 in_channels 仍是 [256, 512, 1024, 2048]，无需改动
)
