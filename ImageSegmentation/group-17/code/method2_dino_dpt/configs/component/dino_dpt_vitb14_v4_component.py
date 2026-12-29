# -*- coding: utf-8 -*-
"""v4 RGB-only: v3 + area-weighted CE/Dice mask loss.

Everything (backbone, ViTDet-aligned pyramid, DA-V2 DPT head, data, schedule)
is identical to v3; the ONLY difference is
``mask_head.loss_mask`` -> ``MaskCEDiceLoss`` (BCE + Dice, area weighted).
"""
_base_ = './dino_dpt_vitb14_v3_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.models.necks.simple_fpn_v3',
        'mmdet.models.necks.dpt_head_v2',
        'mmdet.models.losses.mask_ce_dice',
    ],
    allow_failed_imports=False)

model = dict(
    mask_head=dict(
        loss_mask=dict(
            _delete_=True,  # replace the inherited CrossEntropyLoss
            type='MaskCEDiceLoss',
            ce_weight=1.0,
            dice_weight=1.0,
            area_power=0.5,
            loss_weight=1.0)))

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v4_rgb_s1/pred/test')
