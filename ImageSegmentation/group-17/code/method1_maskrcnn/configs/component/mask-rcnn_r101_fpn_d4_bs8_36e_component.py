# -*- coding: utf-8 -*-
# R101 + 4 通道深度 + 大 batch(8/卡) + 36 epoch。
# 逻辑：bs 从 2 提到 8，iter/epoch 从 902 降到 226；把 epoch 从 24 提到 36，
#       总更新数 226×36 = 8136，接近官方 1x 配方的 10824，LR 仍用线性缩放。
#
# 训练：
#   PORT=29520 bash tools/dist_train.sh \
#       configs/component/mask-rcnn_r101_fpn_d4_bs8_36e_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r101_d4_bs8_36e \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r101_fpn_4ch.pth
_base_ = './mask-rcnn_r101_fpn_d4_component.py'

train_dataloader = dict(batch_size=8, num_workers=8)

train_cfg = dict(max_epochs=36)

# 里程碑按 epoch 等比例后移：24 轮的 [16,22] → 36 轮的 [24,33]
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(type='MultiStepLR', begin=0, end=36, by_epoch=True,
         milestones=[24, 33], gamma=0.1),
]
