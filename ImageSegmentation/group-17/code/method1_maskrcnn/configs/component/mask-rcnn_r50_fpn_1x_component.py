# -*- coding: utf-8 -*-
# Mask R-CNN R50-FPN 在元器件单类 COCO 数据上的微调配置（mmdet 3.x）
#
# 只改配置，不动框架代码。放到 mmdetection/configs/component/ 下即可：
#   cp mask-rcnn_r50_fpn_1x_component.py  <mmdet>/configs/component/
#   cd <mmdet> && bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_1x_component.py 8
#
# 数据目录结构（prepare_coco.py 生成），data_root 见下方：
#   <data_root>/
#     rgb/{train,val,test}/*.png
#     depth/{train,val,test}/*.png        （RGB-D 版本用）
#     hha/{train,val,test}/*.png          （HHA 版本用）
#     annotations/{train,val,test}.json
_base_ = '../mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py'

# ---------------------------------------------------------------- 数据
data_root = '/mnt/afs/liuzhaoxu_/img_seg_datasets_work/'   # 训练/验证/测试数据根目录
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
    outfile_prefix='./work_dirs/component/test')

# ---------------------------------------------------------------- 模型
model = dict(
    roi_head=dict(
        bbox_head=dict(num_classes=num_classes),
        mask_head=dict(num_classes=num_classes)))
# test_cfg 保持 mmdet 默认（rcnn.max_per_img=100）。
# COCO 评测 params.maxDets=[100,300,1000] 中 AP 只取 maxDets=100，
# 每图输出 >100 个预测对 AP 毫无影响，只会白增推理耗时；提交格式本身也限 100/图。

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
