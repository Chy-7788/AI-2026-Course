# -*- coding: utf-8 -*-
# 探针：用 1024 训练出来的模型，在 val 上按 1536 分辨率推理。
# 目的：5–10 分钟判断"提高分辨率"对 segm_mAP_s 到底有多大收益，
#       再决定要不要花 6 小时按 1536 重训。
#
# 只改 test_pipeline 的 Resize 与 batch，不动模型、不动训练配置。
#
# 用法（单卡，避免影响正在跑的训练）：
#   CUDA_VISIBLE_DEVICES=0 python tools/test.py \
#       configs/component/mask-rcnn_r50_fpn_d4_test1536_component.py \
#       /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4_v2/epoch_24.pth \
#       --work-dir /tmp/val1536
#
# 对比基准（1024 推理）：segm_mAP 0.679 / segm_mAP_s 0.348
_base_ = './mask-rcnn_r50_fpn_d4_component.py'

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(1536, 1536), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

# bs1：1536 下单张显存较大，且要和训练共享 GPU
val_dataloader = dict(batch_size=1, num_workers=4,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4,
                       dataset=dict(pipeline=test_pipeline))
