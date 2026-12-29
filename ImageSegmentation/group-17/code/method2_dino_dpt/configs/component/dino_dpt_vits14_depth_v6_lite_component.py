# -*- coding: utf-8 -*-
"""v6_lite RGB-D: v6 depth (Dice+CE, 2048, 1/7 pyramid) with ViT-S/14 + DA-V2 Small DPT."""

_base_ = './dino_dpt_vitb14_depth_v6_component.py'

# ViT-S/14 (embed 384) + Depth-Anything-V2 Small 的 DPT 头
# (features=64, out_channels=[48, 96, 192, 384])
model = dict(
    backbone=dict(arch='vit_small_patch14'),
    neck=dict(in_channels=384),
    dpt=dict(
        in_channels=384,
        features=64,
        out_channels=[48, 96, 192, 384]),
    # DPT 输出通道 = features // 2 = 32，掩码分支同步改
    mask_roi_extractor=dict(out_channels=32),
    mask_head=dict(in_channels=32))

load_from = '/data/work/mmdetection/ckpts/init_all_vits.pth'

test_evaluator = dict(outfile_prefix='/data/work/runs/dino_dpt_v6_lite_depth_s1/pred/test')
