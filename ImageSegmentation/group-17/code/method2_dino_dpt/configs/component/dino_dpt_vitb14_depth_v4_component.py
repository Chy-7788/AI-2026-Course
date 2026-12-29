# -*- coding: utf-8 -*-
"""v4 RGB-D: v3 depth + area-weighted CE/Dice mask loss.

Same as ``dino_dpt_vitb14_depth_v3_component.py`` except the mask loss.
"""
_base_ = './dino_dpt_vitb14_depth_v3_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.datasets.transforms.load_rgbd',
        'mmdet.models.backbones.dinov2_dual_vit',
        'mmdet.models.data_preprocessors.rgbd_preprocessor',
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
    outfile_prefix='/data/work/runs/dino_dpt_v4_depth_s1/pred/test')
