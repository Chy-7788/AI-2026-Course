# -*- coding: utf-8 -*-
# 推理尺度扫描：用同一个 1024 训练的模型，在 val 上分别用 1280/1536/1792 推理，
# 找出 segm_mAP_s 的最优点，再决定正式重训用哪个分辨率。
#
# 尺度通过环境变量传入，一份配置跑三档：
#   for S in 1280 1536 1792; do
#     CUDA_VISIBLE_DEVICES=0 EVAL_SCALE=$S python tools/test.py \
#         configs/component/mask-rcnn_r50_fpn_d4_testscale_component.py \
#         /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4_v2/epoch_24.pth \
#         --work-dir /tmp/val_$S \
#         --cfg-options test_dataloader.dataset.ann_file=annotations/val.json \
#                       test_dataloader.dataset.data_prefix.img=rgb/val/ \
#                       test_evaluator.ann_file=/mnt/afs/liuzhaoxu_/img_seg_datasets_work/annotations/val.json \
#                       test_evaluator.format_only=False
#   done
import os

_base_ = './mask-rcnn_r50_fpn_d4_component.py'

_SCALE = int(os.environ.get('EVAL_SCALE', '1536'))

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(_SCALE, _SCALE), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

val_dataloader = dict(batch_size=1, num_workers=4,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4,
                       dataset=dict(pipeline=test_pipeline))
