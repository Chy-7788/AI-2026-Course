# -*- coding: utf-8 -*-
"""v8 Stage-1 (RGB only, heads only) — 2048 输入.

= v7 的全部设计（SimpleFPN 1/7..1/56 + FFN1024 检测头 + DA-V2 初始化 +
  DPT 冻结），只把输入分辨率从 1536 扩到 2048。
Stage 1 只训练：检测头 / neck / 掩码头（全随机），主干与 DPT 冻结。
"""
_base_ = './dino_dpt_vitb14_v7_component.py'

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

model = dict(
    backbone=dict(frozen=True, unfreeze_last=0),
    dpt=dict(frozen=True))

train_dataloader = dict(batch_size=2, num_workers=8,
                        persistent_workers=True, prefetch_factor=4,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))

load_from = '/data/work/mmdetection/ckpts/init_all_v7.pth'

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v8_rgb_s0/pred/test')
