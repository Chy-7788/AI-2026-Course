# -*- coding: utf-8 -*-
# 换 ResNet-101 骨干（可选：backbone 消融，或你觉得 R50 容量不够时用）
#
# 1) 下权重：
#      mim download mmdet --config mask-rcnn_r101_fpn_2x_coco --dest ./ckpts
# 2) 统一改名：
#      mv ckpts/mask_rcnn_r101_fpn_2x_coco_*.pth ckpts/mask_rcnn_r101_fpn_2x_coco.pth
# 3) 训练：
#      bash tools/dist_train.sh configs/component/mask-rcnn_r101_fpn_component.py 8
#
# 其余（数据、pipeline、24 epoch、lr、评测、max_per_img）全部继承 R50 那份配置，
# 所以这是严格的 "只换骨干" 对照实验。
_base_ = './mask-rcnn_r50_fpn_1x_component.py'

model = dict(backbone=dict(depth=101))

load_from = './ckpts/mask_rcnn_r101_fpn_2x_coco.pth'
