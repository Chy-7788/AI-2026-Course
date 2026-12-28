# -*- coding: utf-8 -*-
"""v6 RGB-only: v4 (Dice+CE) + 2048 input + original 4-level SimpleFPN (1/7..1/56).

Why this combination:
  * 2048 input gives the ViT ~2x pixels per object (patch 14 fixed), so the
    small-object features are extracted at higher effective resolution;
  * the pyramid is capped at 1/7 (the ORIGINAL SimpleFPN), which keeps the
    detection token count at ~114k -- the same as 1024+1/3.5 and only 44% of
    1536+1/3.5 (257k).  The 1/3.5 level was 75% of all detection tokens.

val/test use the same 2048 input; predictions are rescaled back to the
original 1024 coordinate system by mmdet (scale_factor=2.0) before the
metric runs.
"""
_base_ = './dino_dpt_vitb14_v4_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.models.necks.simple_fpn',
        'mmdet.models.necks.simple_fpn_v3',
        'mmdet.models.necks.dpt_head_v2',
        'mmdet.models.losses.mask_ce_dice',
        'mmdet.models.backbones.dinov2_ckpt',
        'mmdet.engine.hooks.tf32_hook',
    ],
    allow_failed_imports=False)

# 原始 4 级金字塔：1/7, 1/14, 1/28, 1/56（最细层停在 1/7）
model = dict(
    neck=dict(
        _delete_=True,
        type='SimpleFPN',
        in_channels=768,
        out_channels=256,
        num_outs=4,
        norm_cfg=dict(type='GN', num_groups=32)))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(2048, 2048), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(2048, 2048), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

# bs2 实测余量充足（2048+1/7 金字塔 bs1 仅 18.7GB）
train_dataloader = dict(batch_size=2, num_workers=8,
                        persistent_workers=True, prefetch_factor=4,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=2, dataset=dict(pipeline=test_pipeline))

custom_hooks = [dict(type='TF32Hook')]

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v6_rgb_s1/pred/test')
