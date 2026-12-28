# -*- coding: utf-8 -*-
# v2 loss + 1536 分辨率（无采样器）。
#
# 关键：area_scale = (1024/1536)^2 = 0.444。
# 时长：约 11 小时（24 epoch）。
#
# 用法：
#   bash tools/dist_train.sh \
#       configs/component/mask-rcnn_swin-t_rgbd_hha_awhead_1536_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/swin_t_3x_hha_loss_v2_1536 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_dual_3x.pth
#
# 结果：best ep20 = AP 0.740 / APs 0.521
_base_ = './mask-rcnn_swin-t_rgbd_hha_awhead_component.py'

img_scale = (1536, 1536)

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
    batch_size=2, num_workers=12, dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))

# 面积阈值换算到 1536 尺度
model = dict(roi_head=dict(mask_head=dict(area_scale=0.444)))
