# -*- coding: utf-8 -*-
"""v4b RGB-only: v3 at 1536 input resolution (train and test).

Single variable vs v3: the Resize scale of the train/test pipelines is
1536 instead of 1024.  Everything else (ViTDet pyramid, DA-V2 DPT head,
loss, schedule) is inherited unchanged.

Predictions are still reported in the original 1024 coordinate system:
``Resize`` records scale_factor=1.5 and ``rescale=True`` maps boxes / masks
back before the metric runs.
"""
_base_ = './dino_dpt_vitb14_v3_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.models.necks.simple_fpn_v3',
        'mmdet.models.necks.dpt_head_v2',
        'mmdet.models.backbones.dinov2_ckpt',
        'mmdet.engine.hooks.tf32_hook',
    ],
    allow_failed_imports=False)

# 1536 + bs2 会 OOM(~80GB)，开梯度检查点后峰值 67.7GB
model = dict(backbone=dict(type='DINOv2ViTCkpt'))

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

# 开启梯度检查点后 bs2 峰值 67.7GB，可以跑
train_dataloader = dict(batch_size=2, num_workers=8,
                        persistent_workers=True, prefetch_factor=4,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))

custom_hooks = [dict(type='TF32Hook')]

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v4b_rgb_s1/pred/test')
