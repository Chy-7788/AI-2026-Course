# -*- coding: utf-8 -*-
# 大 batch 版：每卡 8 张（总 64）。
# 刻意保持"官方配方"：lr、warmup、auto_scale_lr 全部继承默认，不做手工调整。
#
# 为什么 lr 不用改：
#   auto_scale_lr(enable=True, base_batch_size=16) 会在运行时把 lr 乘上
#   (num_gpus × batch_size / 16) = (8 × 8 / 16) = 4，
#   即 0.02 → 0.08，这正是官方的大 batch 线性缩放策略。
#
# 训练：
#   bash tools/dist_train.sh configs/component/mask-rcnn_r50_fpn_mf_bs8_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_mf_bs8 \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/coco_r50_rgbbranch.pth
_base_ = './mask-rcnn_r50_fpn_mf_component.py'

# 每卡 8 张；worker 加倍，保证数据供给
train_dataloader = dict(batch_size=8, num_workers=8)

# 验证/测试 batch 适当加大，纯推理不影响结果
val_dataloader = dict(batch_size=4, num_workers=8)
test_dataloader = dict(batch_size=4, num_workers=8)
