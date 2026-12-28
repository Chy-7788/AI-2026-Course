# -*- coding: utf-8 -*-
# RGB-D（4 通道）版：在 baseline 基础上只改"输入通道 + 深度读取"，
# 其余（数据划分、lr、batch、24 epoch、评测）完全继承 baseline，保证前后可比。
#
# 依赖：mmdet 里要能注册 LoadDepthFromFile
#   cp load_rgbd.py <mmdet>/mmdet/datasets/transforms/
#   并在 <mmdet>/mmdet/datasets/transforms/__init__.py 末尾加：
#       from .load_rgbd import LoadDepthFromFile
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_d4_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth
_base_ = './mask-rcnn_r50_fpn_1x_component.py'

num_classes = 1

# ---------------------------------------------------------------- 管道
# 在 LoadImageFromFile 之后插入深度通道，后续 Resize / Flip 对 4 通道同样生效
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadDepthFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

# ---------------------------------------------------------------- 模型
model = dict(
    # 关键：原生 ResNet 的 frozen_stages=1 会冻结 stem，深度通道永远学不到东西。
    # ResNetDepthStem 只解冻 stem，layer1 及其后保持冻结（与基线一致）。
    backbone=dict(type='ResNetDepthStem', in_channels=4),
    # mmengine 的 DetDataPreprocessor 只支持 1/3 通道，这里用自定义子类
    # img 是 BGR 顺序，所以 RGB 三项的均值按 BGR 给；深度按 0~255 标准化到 ~[-2,2]
    data_preprocessor=dict(
        type='DetDataPreprocessor4',
        mean=[103.53, 116.28, 123.675, 127.5],
        std=[57.375, 57.12, 58.395, 63.75],
        bgr_to_rgb=False),
    roi_head=dict(
        bbox_head=dict(num_classes=num_classes),
        mask_head=dict(num_classes=num_classes)))

# ---------------------------------------------------------------- 训练
# 24 epoch / lr 0.02 / bs16 全部继承；只把"选最优权重"的指标换成主指标 APs
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=4, max_keep_ckpts=2,
                    save_best='coco/segm_mAP_s'))

# 4 通道权重（由 expand_ckpt_4ch.py 生成）；也可用 --cfg-options 覆盖
load_from = '/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth'
