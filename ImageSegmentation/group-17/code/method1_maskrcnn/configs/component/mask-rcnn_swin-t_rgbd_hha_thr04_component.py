# -*- coding: utf-8 -*-
# E7（双 Swin + DS/DC + HHA）的推理参数固化版：mask_thr_binary = 0.4
#
# 背景：实测 mask_thr_binary 取 0.4 时 val 指标优于 0.3 和 0.5（默认）。
#       该参数只影响推理（把 mask 概率图二值化的阈值），不需要重训，
#       但训练时的 val 与最终 test 推理必须用同一个值，否则结果不可比。
#
# 用法：
#   # val 评测
#   bash tools/dist_test.sh configs/component/mask-rcnn_swin-t_rgbd_hha_thr04_component.py \
#       <CKPT> 8 --work-dir /tmp/val_e7_thr04 --cfg-options \
#       test_dataloader.dataset.ann_file=annotations/val.json \
#       test_dataloader.dataset.data_prefix.img=rgb/val/ \
#       test_evaluator.ann_file=<WORK>/annotations/val.json \
#       test_evaluator.format_only=False
#
#   # test 预测（出提交）
#   bash tools/dist_test.sh configs/component/mask-rcnn_swin-t_rgbd_hha_thr04_component.py \
#       <CKPT> 8 --work-dir <OUT> \
#       --cfg-options test_evaluator.outfile_prefix=<OUT>/test
_base_ = './mask-rcnn_swin-t_rgbd_hha_component.py'

model = dict(test_cfg=dict(rcnn=dict(mask_thr_binary=0.4)))
