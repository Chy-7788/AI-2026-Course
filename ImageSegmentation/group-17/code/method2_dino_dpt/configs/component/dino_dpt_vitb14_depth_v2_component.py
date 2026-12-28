# -*- coding: utf-8 -*-
"""v2: RGB-D dual-stream DINOv2 + DA-V2 DPT head + 56x56 masks.

Changes vs ``dino_dpt_vitb14_depth_component.py``:

1. DPT head replaced by ``DPTHeadV2`` -- a 1:1 copy of Depth-Anything-V2's
   fusion trunk, initialised from ``ckpts/init_all_v2.pth`` (converted with
   ``tools/convert_dav2_head.py``).  Faithful to the original: 4 projects,
   4 resize layers, layer1-4_rn, refinenet1-4, output_conv1.
2. The mask branch is kept IDENTICAL to Mask R-CNN / depth-v1: RoIAlign 14x14,
   mask target/head 28x28.  The only change is where the RoI feature comes
   from -- the DA-V2 fused feature (stride 2) instead of the mmseg DPT
   feature (stride 4).
"""
_base_ = './dino_dpt_vitb14_depth_component.py'

custom_imports = dict(
    imports=[
        'mmdet.models', 'mmdet.datasets', 'mmdet.engine',
        'mmdet.visualization', 'mmdet.evaluation',
        'mmdet.datasets.transforms.load_rgbd',
        'mmdet.models.backbones.dinov2_dual_vit',
        'mmdet.models.data_preprocessors.rgbd_preprocessor',
        'mmdet.models.necks.dpt_head_v2',
    ],
    allow_failed_imports=False)

model = dict(
    # DA-V2 ViT-B release: features=128, out_channels=[96,192,384,768]
    dpt=dict(
        _delete_=True,  # replace the mmseg-style DPTFusion entirely
        type='DPTHeadV2',
        in_channels=768,
        features=128,
        out_channels=[96, 192, 384, 768],
        use_bn=False,
        out_stride=2),
    mask_roi_extractor=dict(
        out_channels=64,
        featmap_strides=[2],
        roi_layer=dict(type='RoIAlign', output_size=14, sampling_ratio=0)),
    mask_head=dict(in_channels=64),
    # mask_size stays at the default 28 -> same as the Mask R-CNN baseline
)

test_evaluator = dict(
    outfile_prefix='/data/work/runs/dino_dpt_depth_v2_s1/pred/test')

load_from = '/data/work/mmdetection/ckpts/init_all_v2.pth'
