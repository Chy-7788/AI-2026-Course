# -*- coding: utf-8 -*-
"""v3 depth warm-restart fine-tune (plan B).

Continues from the 24-epoch v3 depth run with a fresh, gentle cosine cycle:
peak lr 2e-5 (1/5 of the original), 12 epochs, cosine down to 1e-7.
The backbone keeps the S1 setting (last 4 blocks trainable, lr x0.1).

New outputs go to a separate directory so the original best checkpoint is
never overwritten:

    /data/work/runs/dino_dpt_v3_depth_s1_ft
"""
_base_ = './dino_dpt_vitb14_depth_v3_component.py'

# start from the best v3 depth checkpoint (selected by segm APs)
load_from = ('/data/work/runs/dino_dpt_v3_depth_s1/'
             'best_coco_segm_mAP_s_epoch_24.pth')

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_interval=1)          # validate every epoch, pick best APs

optim_wrapper = dict(
    optimizer=dict(lr=2e-5),              # gentle restart (was 1e-4)
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.01, by_epoch=False, begin=0,
         end=200),
    dict(type='CosineAnnealingLR', T_max=max_epochs, eta_min=1e-7,
         begin=0, end=max_epochs, by_epoch=True),
]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2,
                    save_best='coco/segm_mAP_s'))

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_v3_depth_s1_ft/pred/test')
