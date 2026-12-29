# -*- coding: utf-8 -*-
# E7（双 Swin + DS/DC + HHA）的推理尺度消融配置。
#
# 用法：
#   for S in 1024 1536; do
#     CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PORT=2977$S EVAL_SCALE=$S \
#     bash tools/dist_test.sh \
#       configs/component/mask-rcnn_swin-t_rgbd_hha_testscale_component.py \
#       <CKPT> 8 --work-dir /out_$S \
#       --cfg-options test_dataloader.dataset.ann_file=annotations/val.json \
#                     test_dataloader.dataset.data_prefix.img=rgb/val/ \
#                     test_evaluator.ann_file=.../annotations/val.json \
#                     test_evaluator.format_only=False
#   done
import os

_base_ = './mask-rcnn_swin-t_rgbd_hha_component.py'

_SCALE = int(os.environ.get('EVAL_SCALE', '1024'))

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadHHAFromFile'),                     # ★ HHA 三通道
    dict(type='Resize', scale=(_SCALE, _SCALE), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

# 双 Swin 在 1536 下显存很大，推理也用 bs1
val_dataloader = dict(batch_size=1, num_workers=4,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4,
                       dataset=dict(pipeline=test_pipeline))
