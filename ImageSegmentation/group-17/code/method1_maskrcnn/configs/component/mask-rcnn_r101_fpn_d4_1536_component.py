# -*- coding: utf-8 -*-
# R101 + 4 通道深度 + 1536 训练/推理。
# 依据：线上榜单 0.2955 来自 "R50 + 1536 训练 + 1536 推理"，
#       比 "1024 训练 + 1536 推理"（0.27）更高，说明按 1536 训练是当前最优路线。
#       这里把 backbone 换成 R101，验证"更深 + 高分辨率"能否继续涨。
#
# 权重：R101 的 4 通道权重（expand_ckpt_4ch.py 从 COCO R101 扩出）
#   --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r101_fpn_4ch.pth
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r101_fpn_d4_1536_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r101_d4_1536 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r101_fpn_4ch.pth
_base_ = './mask-rcnn_r101_fpn_d4_component.py'

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

# R101 比 R50 重约 1.5 倍，1536² 下每卡 2 张先试；OOM 就降到 1
train_dataloader = dict(batch_size=2, num_workers=8,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=1, num_workers=8,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=8,
                       dataset=dict(pipeline=test_pipeline))
