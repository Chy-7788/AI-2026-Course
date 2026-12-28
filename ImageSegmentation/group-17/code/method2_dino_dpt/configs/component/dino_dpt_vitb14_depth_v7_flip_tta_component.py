# -*- coding: utf-8 -*-
"""v7 depth 的「水平翻转」测试配置（翻转 TTA 的第二个视图，1536）。"""
_base_ = './dino_dpt_vitb14_depth_v7_component.py'

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='RandomFlip', prob=1.0, direction='horizontal'),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

test_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))

test_evaluator = dict(
    outfile_prefix='/data/work/runs/flip_tta_v7/pred/flip')
