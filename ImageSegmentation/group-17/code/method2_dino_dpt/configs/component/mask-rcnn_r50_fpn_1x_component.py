# -*- coding: utf-8 -*-
# Mask R-CNN R50-FPN 在元器件单类 COCO 数据上的微调配置（mmdet 3.x）
#
# 数据目录结构（prepare_coco.py 生成）：
#   /data/component/
#     rgb/{train,val,test}/*.png
#     annotations/{train,val,test}.json
#
# 只改配置，不动框架代码。放到 mmdetection/configs/component/ 下即可：
#   cp mask-rcnn_r50_fpn_1x_component.py  <mmdet>/configs/component/
#
# 训练命令参考（上次）：
# bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_1x_component.py 8     \
#      --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50     \
#      --cfg-options load_from="$CKPT"  
#
# 不设置 --work-dir时，默认存在 ./work_dirs/<config_name>/ 文件夹下,形如
#  work_dirs/
#   └── mask-rcnn_r50_fpn_1x_component/      ← <config_name>（去掉 .py）
#       ├── best_coco_segm_mAP_s_epoch_24.pth
#       ├── epoch_23.pth
#       ├── epoch_24.pth              (最后几个测过val集的pth)
#       ├── last_checkpoint
#       ├── mask-rcnn_r50_fpn_1x_component.py   ← 配置副本
#       └── 20261101_093012/                     ← 时间戳子目录
#           ├── 20261101_093012.log
#           └── vis_data/
#
# 用训好的权重跑test数据集，例如:
# cd /mnt/afs/liuzhaoxu_/mmdetection
# CKPT_TAG=r50_ep8 bash tools/dist_test.sh path/to/config path/to/checkpoint(.pth) 8
#
# 结果在 ./work_dirs/pred_<CKPT_TAG>/ 下bbox和segm两个json
#        ./work_dirs/<config_name>/ 下以时间戳记录日志
#

import os
CKPT_TAG = os.environ.get('CKPT_TAG', 'unknown')       # 运行时指定，如 r50_ep8 / r50_ep24
pred_root = os.environ.get('PRED_ROOT',
                           f'./work_dirs/pred_{CKPT_TAG}')

_base_ = '../mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py'

# ---------------------------------------------------------------- 数据
data_root = '/mnt/afs/liuzhaoxu_/img_seg_datasets_work/'
metainfo = dict(classes=('component',), palette=[(220, 20, 60)])
num_classes = 1

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),   # 原图就是 1024²，不要降到 800
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img='rgb/train/'),
        metainfo=metainfo,
        serialize_data=False,          # 45 万条标注，别让每个 worker 重新序列化
        filter_cfg=dict(filter_empty_gt=True, min_size=8),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='rgb/val/'),
        metainfo=metainfo,
        test_mode=True,
        serialize_data=False,
        pipeline=test_pipeline))
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric=['bbox', 'segm'],           # segm 里就有 APs / APm / APl
    classwise=False,
    format_only=False)

test_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/test.json',
        data_prefix=dict(img='rgb/test/'),
        metainfo=metainfo,
        test_mode=True,
        serialize_data=False,
        pipeline=test_pipeline))
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test.json',
    metric=['bbox', 'segm'],
    format_only=True,                  # test 没有标注，只导出 COCO results
    outfile_prefix=f'{pred_root}/test')

# ---------------------------------------------------------------- 模型
model = dict(
    roi_head=dict(
        bbox_head=dict(num_classes=num_classes),
        mask_head=dict(num_classes=num_classes)),
    test_cfg=dict(rcnn=dict(max_per_img=300)))   # 默认 100，你们一图最多 96 个实例

# ---------------------------------------------------------------- 训练
max_epochs = 24                        # 约 21.6k iter；只想要快速冒烟就改 12 + milestones=[8, 11]
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=4)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='AmpOptimWrapper',            # 混合精度；bf16 可加 dtype='bfloat16'
    optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[16, 22], gamma=0.1),   # 2/3 与 11/12 处各降一次 lr
]

# 8 卡 × batch 2 = 16，正好等于 base_batch_size；换卡数时自动缩放 lr
auto_scale_lr = dict(enable=True, base_batch_size=16)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=4, max_keep_ckpts=2,
                    save_best='coco/segm_mAP'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

# COCO 预训练权重；80 类头会被自动跳过（shape mismatch 只 warning）。
# 下载不稳就用：mim download mmdet --config mask-rcnn_r50_fpn_1x_coco --dest ./ckpts
load_from = ('https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/'
             'mask_rcnn_r50_fpn_1x_coco/mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d8.pth')
