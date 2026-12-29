# -*- coding: utf-8 -*-
# 双分支 Swin-T + 分层融合（DA-Fusion 风格），其余继承多层融合版
# （数据管道、4 通道深度归一化、24 epoch、评测都与前面一致）。
#
# 依赖（mmdet 里需要注册 RGBDSwinFusion）：
#   cp depth/rgbd_swin_fusion.py <mmdet>/mmdet/models/backbones/
#   并在 backbones/__init__.py 末尾加：
#       from .rgbd_swin_fusion import RGBDSwinFusion
#
# 权重（必须用 load_from 提供，backbone 两个分支都从 COCO 权重起步）：
#   python depth/remap_ckpt_for_fusion.py \
#       --src <mask_rcnn_swin-t-p4-w7_fpn_1x_coco_*.pth> \
#       --dst /mnt/afs/liuzhaoxu_/ckpts/swin_t_coco_dual.pth --duplicate dpt
#
# 训练（Swin 更吃显存，建议每卡 4 张）：
#   PORT=29510 bash tools/dist_train.sh configs/component/mask-rcnn_swin-t_rgbd_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/swin_t_hybrid \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_coco_dual.pth
_base_ = './mask-rcnn_r50_fpn_mf_component.py'

model = dict(
    # fusion: 'gate' | 'hybrid'（stage1/2 门控 + stage3/4 可变形注意力）| 'ds_all'
    # init_cfg 留空：backbone 权重全部来自 load_from，避免联网下载
    backbone=dict(
        type='RGBDSwinFusion',
        embed_dims=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        patch_size=4,
        pretrain_img_size=224,
        drop_path_rate=0.2,
        fusion='hybrid',
        ds_heads=8,
        ds_points=4,
        # 必须显式写 None：父配置里有 torchvision://resnet50 的 init_cfg，
        # 会被递归合并进来，导致 Swin 去加载 ResNet 权重（key 全不匹配而报错）。
        init_cfg=None),
    # Swin 的四层通道是 96/192/384/768，FPN 必须跟着改
    neck=dict(in_channels=[96, 192, 384, 768]),
)

# Swin 显存占用更高，每卡 4 张
train_dataloader = dict(batch_size=4, num_workers=8)
val_dataloader = dict(batch_size=2, num_workers=8)
