# -*- coding: utf-8 -*-
"""v5 RGB-only: v4 (Dice+CE mask loss) at 1536 resolution.

Single variable vs v3: the Resize scale of the train/test pipelines is
1536 instead of 1024.  Everything else (ViTDet pyramid, DA-V2 DPT head,
loss, schedule) is inherited unchanged.

Predictions are still reported in the original 1024 coordinate system:
``Resize`` records scale_factor=1.5 and ``rescale=True`` maps boxes / masks
back before the metric runs.
"""
_base_ = './dino_dpt_vitb14_v4_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.models.necks.simple_fpn_v3',
        'mmdet.models.losses.mask_ce_dice',
        'mmdet.models.necks.dpt_head_v2',
        'mmdet.models.backbones.dinov2_ckpt',
        'mmdet.engine.hooks.tf32_hook',
    ],
    allow_failed_imports=False)

# bs1 + 不开梯度检查点：显存 ~39GB（安全），省掉反向重算
model = dict(backbone=dict(type='DINOv2ViT'))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

# bs1：iter 数翻倍、每 iter 减半，总时长接近；显存只用 ~39GB
train_dataloader = dict(batch_size=1, num_workers=8,
                        persistent_workers=True, prefetch_factor=4,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))

custom_hooks = [dict(type='TF32Hook')]

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v5_rgb_s1/pred/test')
