# -*- coding: utf-8 -*-
# Swin 双分支模型的推理尺度消融（不重训，只改测试分辨率）。
# 用法（Swin 训完后）：
#   for S in 1280 1536; do
#     CUDA_VISIBLE_DEVICES=0 EVAL_SCALE=$S python tools/test.py \
#         configs/component/mask-rcnn_swin-t_rgbd_testscale_component.py \
#         /mnt/afs/liuzhaoxu_/runs/swin_t_hybrid/epoch_N.pth \
#         --work-dir /tmp/swin_$S \
#         --cfg-options test_dataloader.dataset.ann_file=annotations/val.json \
#                       test_dataloader.dataset.data_prefix.img=rgb/val/ \
#                       test_evaluator.ann_file=/mnt/afs/liuzhaoxu_/img_seg_datasets_work/annotations/val.json \
#                       test_evaluator.format_only=False
#   done
#
# 对照：R50-4ch @1536 推理 = segm_mAP 0.664 / segm_mAP_s 0.423
import os

_base_ = './mask-rcnn_swin-t_rgbd_component.py'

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

# Swin 显存占用高，推理也用 bs1
val_dataloader = dict(batch_size=1, num_workers=4,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4,
                       dataset=dict(pipeline=test_pipeline))
