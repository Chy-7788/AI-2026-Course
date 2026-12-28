# -*- coding: utf-8 -*-
# R50 + 4ch + 1024 + 小目标过采样（修正版）
#
# 上一版（bs16 + auto lr 0.16 + warmup 1000）不收敛，原因：
#   ① lr = 0.02×8 = 0.16，是标准值的 8 倍；
#   ② warmup 1000 iter ≈ 8.8 个 epoch，占 24 轮的 37%；
#   ③ bs16 只有 113 iter/epoch，整轮仅 2712 次更新。
#
# 本版：
#   bs 8       → 226 iter/epoch，24 轮共 5,424 次更新（≈ 官方 1x 的一半，合理）
#   lr 0.04    → 线性缩放的 2 倍（保守；标准是 0.02@总batch16，这里总batch 64）
#   warmup 400 → 约 1.8 个 epoch
#
# 对照：E2（无过采样、bs2/lr0.02）val APs = 0.348
#
# 训练：
#   bash tools/dist_train.sh \
#       configs/component/mask-rcnn_r50_fpn_d4_smallobj_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4_smallobj_v2 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth
_base_ = './mask-rcnn_r50_fpn_d4_component.py'

# alpha=1.0 + ratio_cap=3.0：小目标最多的图最多被抽 4 倍
train_dataloader = dict(
    batch_size=4,
    num_workers=8,
    sampler=dict(type='SmallObjWeightedSampler', alpha=1.0,
                 ratio_cap=3.0, shuffle=True))

# lr 交给 auto_scale_lr：0.02 × (4×8/16) = 0.04
auto_scale_lr = dict(enable=True, base_batch_size=16)

# warmup 从 1000 缩到 400 iter（bs4 下约 0.9 个 epoch）
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=400),
    dict(type='MultiStepLR', begin=0, end=24, by_epoch=True,
         milestones=[16, 22], gamma=0.1),
]
