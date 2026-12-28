# -*- coding: utf-8 -*-
# 多层融合版：RGB(ResNet-50) + 深度(ResNet-18) 双流，在 FPN 四个层级融合。
# 其余（数据管道、深度归一化、24 epoch、lr、评测）完全继承 4 通道版。
#
# 依赖（mmdet 里需要注册 RGBDResNetFusion）：
#   cp depth/rgbd_fusion.py <mmdet>/mmdet/models/backbones/
#   并在 <mmdet>/mmdet/models/backbones/__init__.py 末尾加：
#       from .rgbd_fusion import RGBDResNetFusion
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_mf_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_mf
_base_ = './mask-rcnn_r50_fpn_d4_component.py'

model = dict(
    backbone=dict(
        type='RGBDResNetFusion',
        depth=50,              # RGB 分支
        depth_backbone=18,     # 深度分支
    ),
)
