# -*- coding: utf-8 -*-
# R50 + 4ch + 1536 + 小目标过采样（当前 val APs 最好的配方 + 数据增强）。
#
# 目的：让小目标密集的图被采到更多次，直接针对 APs。
# 说明：采样带放回，每 epoch 总步数不变（仍是 902 iter），只改变"抽样分布"。
#
# 依赖：
#   cp depth/size_aware_sampler.py <mmdet>/mmdet/datasets/
#   echo "from .size_aware_sampler import SmallObjWeightedSampler" >> \
#        <mmdet>/mmdet/datasets/__init__.py
#
# 训练：
#   bash tools/dist_train.sh \
#       configs/component/mask-rcnn_r50_fpn_d4_1536_smallobj_component.py 8 \
#       --work-dir /mnt/afs/liuzhaoxu_/runs/mmdet_r50_d4_1536_smallobj \
#       --cfg-options load_from=/mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth
_base_ = './mask-rcnn_r50_fpn_d4_1536_component.py'

# alpha=1.0：小目标数达均值的图，被抽中概率约为普通图的 2 倍
train_dataloader = dict(
    sampler=dict(type='SmallObjWeightedSampler', alpha=1.0, shuffle=True))
