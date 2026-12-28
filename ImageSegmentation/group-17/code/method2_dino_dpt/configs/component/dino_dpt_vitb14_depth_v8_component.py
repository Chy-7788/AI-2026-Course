# -*- coding: utf-8 -*-
"""v8 Stage-2 (RGB-D dual-stream, all unfrozen) — 2048 输入.

= v7 depth 的全部设计 + 2048 输入。Stage 2 解冻全部权重（主干低学习率），
权重由 Stage-1 的 checkpoint 热启动（runner 传 load_from）。
"""
_base_ = './dino_dpt_vitb14_depth_v7_component.py'

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(2048, 2048), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(2048, 2048), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

model = dict(
    backbone=dict(frozen=False, unfreeze_last=12),
    dpt=dict(frozen=False))

train_dataloader = dict(batch_size=2, num_workers=8,
                        persistent_workers=True, prefetch_factor=4,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))

load_from = '/data/work/mmdetection/ckpts/init_all_v7.pth'

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v8_depth_s1/pred/test')
