# -*- coding: utf-8 -*-
# v2 loss + 2048 分辨率（无采样器）。
#
# 关键：area_scale = (1024/2048)^2 = 0.25，
#       否则 2048 下 GT 掩码面积整体放大 4 倍，几乎没有实例落进 <1024。
#
# 显存：2048^2 是 1024^2 的 4 倍，bs=2 约 35 GB/卡（H100 80G 可跑）。
# 时长：约 17-20 小时（24 epoch，每 epoch 902 iter）。
#
# 用法：
#   bash tools/dist_train.sh \
#       configs/component/mask-rcnn_swin-t_rgbd_hha_awhead_2048_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/swin_t_3x_hha_loss_v2_2048 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_dual_3x.pth
#
# 对照：v2 @1024 = 0.726 / 0.479；v2 @1536 = 0.740 / 0.521
_base_ = './mask-rcnn_swin-t_rgbd_hha_awhead_component.py'

img_scale = (2048, 2048)

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadHHAFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadHHAFromFile'),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

train_dataloader = dict(
    batch_size=2, num_workers=8, dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))

# 面积阈值换算到 2048 尺度
model = dict(roi_head=dict(mask_head=dict(area_scale=0.25)))
