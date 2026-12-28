# -*- coding: utf-8 -*-
# DA-Fusion 复现版：双 Swin-T 分支 + 论文的 DS/DC 融合 + HHA 深度编码。
#
# 与论文一致的：
#   - 双分支 Swin-T（RGB / HHA 三通道深度）
#   - 每个 stage：DS（可变形自注意力，模态内精修）→ DC（双向可变形交叉注意力，concat 融合）
#   - 多层融合（4 个 stage 各一次）
#
# 与论文不一致的（受时间限制）：
#   - 检测/分割头仍是 Mask R-CNN（论文是 Mask2Former 式 pixel decoder + transformer decoder）
#
# 依赖：
#   cp depth/make_hha.py           <mmdet>/mmdet/datasets/transforms/ 附近随便放（离线脚本）
#   cp depth/load_rgbd.py          <mmdet>/mmdet/datasets/transforms/   并在 __init__.py 加
#       from .load_rgbd import LoadDepthFromFile, DetDataPreprocessor4, LoadHHAFromFile
#   cp depth/rgbd_swin_fusion.py   <mmdet>/mmdet/models/backbones/
#
# 数据：先跑 HHA 预计算
#   python depth/make_hha.py --depth /mnt/afs/liuzhaoxu_/img_seg_datasets/depth \
#                            --out   /mnt/afs/liuzhaoxu_/img_seg_datasets/hha \
#                            --splits train,val,test --workers 16
#   然后在 img_seg_datasets_work 下建软链： ln -s .../hha hha
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_swin-t_rgbd_hha_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/swin_t_dafusion_hha \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/swin_t_coco_dual.pth
_base_ = './mask-rcnn_swin-t_rgbd_component.py'

# ---------------------------------------------------------------- 管道
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadHHAFromFile'),                 # RGB 3 + HHA 3 = 6 通道
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadHHAFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor')),
]
train_dataloader = dict(batch_size=2, num_workers=8,
                        dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(batch_size=1, num_workers=8,
                      dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(batch_size=1, num_workers=8,
                       dataset=dict(pipeline=test_pipeline))

# ---------------------------------------------------------------- 模型
model = dict(
    backbone=dict(
        type='RGBDSwinFusion',
        fusion='dsdc_all',            # 论文：每层 DS + DC
        depth_in_channels=3,          # HHA 三通道
        ds_heads=8,
        ds_points=4,
        init_cfg=None),               # 权重全部来自 load_from
    # 6 通道：BGR + HHA，预处理器需要 6 个 mean/std
    data_preprocessor=dict(
        type='DetDataPreprocessor4',
        mean=[103.53, 116.28, 123.675, 127.5, 127.5, 127.5],
        std=[57.375, 57.12, 58.395, 63.75, 63.75, 63.75],
        bgr_to_rgb=False),
    neck=dict(in_channels=[96, 192, 384, 768]),
)
