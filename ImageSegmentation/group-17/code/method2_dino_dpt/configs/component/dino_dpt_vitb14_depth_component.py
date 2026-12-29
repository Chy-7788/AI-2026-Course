# -*- coding: utf-8 -*-
"""RGB-D version: DINOv2 dual stream (RGB + depth), features summed.

Everything else (detector, neck, DPT, mask head, schedule) follows
``dino_dpt_vitb14_s1_component.py``.  Only new files are used:

  mmdet/models/backbones/dinov2_dual_vit.py
  mmdet/models/data_preprocessors/rgbd_preprocessor.py
  mmdet/datasets/transforms/load_rgbd.py   (already in the repo)

Train (stage-1 style, unfreeze last 4 blocks):
  bash configs/component/run_dino_dpt_depth.sh train

Train (stage-0 style, frozen ViT, only the depth stem trains):
  bash configs/component/run_dino_dpt_depth.sh train-s0
"""
_base_ = './dino_dpt_vitb14_s1_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.datasets.transforms.load_rgbd',
        'mmdet.models.backbones.dinov2_dual_vit',
        'mmdet.models.data_preprocessors.rgbd_preprocessor',
    ],
    allow_failed_imports=False)

# ---------------------------------------------------------------- 4ch input
data_preprocessor = dict(
    type='RGBDPreprocessor',
    mean=[123.675, 116.28, 103.53, 127.5],
    std=[58.395, 57.12, 57.375, 63.75],
    bgr_to_rgb=True,
    pad_size_divisor=14)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='DINOv2DualViT',
        arch='vit_base_patch14',
        out_indices=(2, 5, 8, 11),
        frozen=False,
        unfreeze_last=4),
)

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

load_from = '/data/work/mmdetection/ckpts/init_all.pth'

# depth-specific prediction prefix so it never collides with the RGB runs
test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_depth_s1/pred/test')
