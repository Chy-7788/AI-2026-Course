# -*- coding: utf-8 -*-
"""v3 RGB-D: same as v3 RGB but the backbone sees RGB + depth.

Only depth-related pieces are overridden; the detection pyramid
(SimpleFPNv3, strides 3.5/7/14/28) and the DA-V2 DPT head are inherited
unchanged from ``dino_dpt_vitb14_v3_component.py``.
"""
_base_ = './dino_dpt_vitb14_v3_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.datasets.transforms.load_rgbd',
        'mmdet.models.backbones.dinov2_dual_vit',
        'mmdet.models.data_preprocessors.rgbd_preprocessor',
        'mmdet.models.necks.simple_fpn_v3',
        'mmdet.models.necks.dpt_head_v2',
    ],
    allow_failed_imports=False)

data_preprocessor = dict(
    type='RGBDPreprocessor',
    mean=[123.675, 116.28, 103.53, 127.5],
    std=[58.395, 57.12, 57.375, 63.75],
    bgr_to_rgb=True,
    pad_size_divisor=14)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(type='DINOv2DualViT'))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v3_depth_s1/pred/test')
