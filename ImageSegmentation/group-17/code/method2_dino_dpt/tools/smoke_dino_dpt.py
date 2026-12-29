# -*- coding: utf-8 -*-
"""One-step forward/backward smoke test for the DINO+DPT model."""
import argparse

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import load_checkpoint

from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
try:  # optional depth modules
    import mmdet.models.backbones.dinov2_dual_vit  # noqa: F401
    import mmdet.models.data_preprocessors.rgbd_preprocessor  # noqa: F401
except Exception:
    pass
from mmengine.structures import InstanceData
from mmdet.structures import DetDataSample
from mmdet.structures.mask import BitmapMasks


def build_samples(num_imgs, h, w, num_inst=6):
    samples = []
    for i in range(num_imgs):
        x1 = torch.rand(num_inst) * (w - 200) + 50
        y1 = torch.rand(num_inst) * (h - 200) + 50
        bw = torch.rand(num_inst) * 120 + 30
        bh = torch.rand(num_inst) * 120 + 30
        boxes = torch.stack([x1, y1, x1 + bw, y1 + bh], dim=1)
        labels = torch.zeros(num_inst, dtype=torch.long)
        masks = np.zeros((num_inst, h, w), dtype=np.uint8)
        for j in range(num_inst):
            xa, ya, xb, yb = boxes[j].long().tolist()
            masks[j, ya:yb, xa:xb] = 1
        ds = DetDataSample()
        ds.set_metainfo(
            dict(img_id=i, img_path=f'{i}.png', ori_shape=(h, w),
                 img_shape=(h, w), scale_factor=(1., 1.)))
        ds.gt_instances = InstanceData()
        ds.gt_instances.bboxes = boxes
        ds.gt_instances.labels = labels
        ds.gt_instances.masks = BitmapMasks(masks, h, w)
        samples.append(ds)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                        default='configs/component/dino_dpt_vitb14_component.py')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--load', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--channels', type=int, default=3)
    args = parser.parse_args()

    register_all_modules()
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    print('model built, params(M) =',
          round(sum(p.numel() for p in model.parameters()) / 1e6, 1))

    if args.load:
        load_checkpoint(model, cfg.load_from, map_location='cpu')
        print('checkpoint loaded:', cfg.load_from)

    device = 'cpu' if args.cpu else 'cuda'
    model = model.to(device).train()
    samples = build_samples(args.batch, args.size, args.size)
    inputs = [torch.rand(args.channels, args.size, args.size, device=device)
              for _ in range(args.batch)]
    data = model.data_preprocessor(dict(inputs=inputs, data_samples=samples),
                                   training=True)
    print('input shape', tuple(data['inputs'].shape))

    torch.cuda.reset_peak_memory_stats() if device == 'cuda' else None
    losses = model.loss(data['inputs'], data['data_samples'])
    total = sum(v for k, v in losses.items() if 'loss' in k)
    total.backward()
    if device == 'cuda':
        print('peak mem (GB) =',
              round(torch.cuda.max_memory_allocated() / 1024**3, 2))
    for k, v in losses.items():
        print(f'  {k}: {float(v.detach()):.4f}')


if __name__ == '__main__':
    main()
