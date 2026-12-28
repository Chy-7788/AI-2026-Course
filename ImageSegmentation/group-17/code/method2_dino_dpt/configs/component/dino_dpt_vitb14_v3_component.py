# -*- coding: utf-8 -*-
"""v3 RGB-only: ViTDet-aligned simple pyramid (extra 1/3.5 level) + DA-V2 DPT.

Standalone config (no inheritance).  The only difference from v2 is the
detection feature pyramid: SimpleFPNv3 emits strides (3.5, 7, 14, 28)
instead of (7, 14, 28, 56), i.e. one level finer and ViTDet's scale ratio.

Pipeline
--------
image (3x1024x1024, padded to 1036 = 74*14)
  -> DINOv2 ViT-B/14 (frozen, blocks 2/5/8/11)
     -> SimpleFPN (1/7, 1/14, 1/28, 1/56) -> DINO encoder/decoder -> boxes
     -> DPT fusion (-> 1/4 dense map) -> RoIAlign -> FCNMaskHead -> masks

Train:
  bash tools/dist_train.sh configs/component/dino_dpt_vitb14_component.py 8 \
      --work-dir /data/work/runs/dino_dpt_vitb14
"""

default_scope = 'mmdet'
custom_imports = dict(
    imports=['mmdet.models', 'mmdet.datasets', 'mmdet.engine',
             'mmdet.visualization', 'mmdet.evaluation',
             'mmdet.models.necks.simple_fpn_v3',
             'mmdet.models.necks.dpt_head_v2'],
    allow_failed_imports=False)

data_root = '/data/work/img_seg_datasets/'
metainfo = dict(classes=('component', ), palette=[(220, 20, 60)])
num_classes = 1

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img='rgb/train/'),
        metainfo=metainfo,
        serialize_data=False,
        filter_cfg=dict(filter_empty_gt=True, min_size=8),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=4,  # 推理无梯度，bs4 只为提速，不影响指标
    num_workers=8,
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
test_dataloader = dict(
    batch_size=4,  # 同上
    num_workers=8,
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

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric=['bbox', 'segm'],
    classwise=False,
    format_only=False)
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test.json',
    metric=['bbox', 'segm'],
    format_only=True,
    outfile_prefix='/data/work/runs/dino_dpt_v3_rgb_s1/pred/test')

model = dict(
    type='DINOMask',
    num_queries=900,
    with_box_refine=True,
    as_two_stage=True,
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=14),
    backbone=dict(
        type='DINOv2ViT',
        arch='vit_base_patch14',
        out_indices=(2, 5, 8, 11),
        frozen=False,
        unfreeze_last=4),
    neck=dict(
        type='SimpleFPNv3',
        in_channels=768,
        out_channels=256,
        norm_cfg=dict(type='GN', num_groups=32)),
    encoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=2048, ffn_drop=0.0))),
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            cross_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=2048, ffn_drop=0.0)),
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128, normalize=True, offset=0.0, temperature=20),
    bbox_head=dict(
        type='DINOHead',
        num_classes=num_classes,
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
    dn_cfg=dict(
        label_noise_scale=0.5,
        box_noise_scale=1.0,
        group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=100)),
    train_cfg=dict(
        assigner=dict(
            type='HungarianAssigner',
            match_costs=[
                dict(type='FocalLossCost', weight=2.0),
                dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                dict(type='IoUCost', iou_mode='giou', weight=2.0)
            ])),
    # NOTE: max_per_img=100 是刻意设的。COCOeval 的 AP(第一行) 用 maxDets=100，
    # 而 AP50/AP75/APs/APm/APl 用 params.maxDets[2]（mmdet 默认 1000）。
    # 每图最多 100 个检测时 [:1000] 与 [:100] 完全等价，因此所有指标都与
    # 官方提交口径（maxDets=100）严格一致。
    test_cfg=dict(max_per_img=100, mask_thr_binary=0.5),
    dpt=dict(
        type='DPTHeadV2',
        in_channels=768,
        features=128,
        out_channels=[96, 192, 384, 768],
        use_bn=False,
        out_stride=2),
    mask_roi_extractor=dict(
        type='SingleRoIExtractor',
        roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0),
        out_channels=64,
        featmap_strides=[2]),
    mask_head=dict(
        type='FCNMaskHead',
        num_convs=4,
        in_channels=64,
        conv_out_channels=256,
        num_classes=num_classes,
        loss_mask=dict(
            type='CrossEntropyLoss', use_mask=True, loss_weight=1.0)),
)

# ---------------------------------------------------------------- training
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=4)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

model_wrapper_cfg = dict(
    type='MMDistributedDataParallel', find_unused_parameters=True)

optim_wrapper = dict(
    type='AmpOptimWrapper',
    dtype='bfloat16',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=1e-4),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=1000),
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[16, 22], gamma=0.1),
]

auto_scale_lr = dict(enable=True, base_batch_size=16)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=4, max_keep_ckpts=2,
                    save_best='coco/segm_mAP_s'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='DetLocalVisualizer', vis_backends=vis_backends,
                  name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = '/data/work/mmdetection/ckpts/init_all_v2.pth'
resume = False
