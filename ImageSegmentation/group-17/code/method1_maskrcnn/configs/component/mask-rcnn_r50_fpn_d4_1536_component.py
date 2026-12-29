# -*- coding: utf-8 -*-
# 1536 分辨率版：训练和测试都用 1536，修掉"1024 训练 / 1536 推理"造成的大目标退化。
#
# 依据（1024 训练 + 1536 推理，val）：
#   segm_mAP_s 0.348 → 0.423 (+7.5)   ← 小目标明显受益
#   segm_mAP_l 0.866 → 0.715 (−15)    ← 大目标因尺度错配退化
#   训练也改成 1536 后，大目标应能恢复，APs 保持。
#
# 配方刻意与 0.679 那版（bs2 / lr 0.02 / 24 epoch）完全一致，
# 唯一变量是分辨率，保证报告里是干净的单变量对比。
#
# 时长：iter/epoch = 902，1536 下单 iter 约为 1024 的 2.2 倍 → 约 7–9 h / 24 轮。
# 显存：每卡约 40 GB（bs2）。
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_d4_1536_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4_1536 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth
_base_ = './mask-rcnn_r50_fpn_d4_component.py'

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

# 与 1024 版相同的 batch（每卡 2），只改分辨率；lr 仍由 auto_scale_lr 保持 0.02
train_dataloader = dict(batch_size=2, num_workers=8,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=1, num_workers=8,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=8,
                       dataset=dict(pipeline=test_pipeline))
