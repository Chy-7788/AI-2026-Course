# -*- coding: utf-8 -*-
"""Build the ViT-S init checkpoint for the v5_lite / v6_lite configs.

Combines three sources:

* ``--base_init`` : an existing init checkpoint (e.g. ``init_all_v2.pth``);
  everything except ``backbone.*`` / ``dpt.*`` / ``neck.*`` / ``mask_head.*``
  is reused (the DINO detection transformer is backbone-width agnostic).
* ``--dinov2``    : ``dinov2_vits14_pretrain.pth``  -> ``backbone.*``
* ``--dav2``      : ``depth_anything_v2_vits.pth``  -> ``dpt.*``
  (``depth_head.*`` renamed, ``scratch.output_conv2`` dropped)

Usage:
    python tools/merge_init_small.py \
        --base_init ckpts/init_all_v2.pth \
        --dinov2    ckpts/dinov2_vits14_pretrain.pth \
        --dav2      ckpts/depth_anything_v2_vits.pth \
        --out       ckpts/init_all_vits.pth
"""
import argparse
import os

import torch


def load_state(path):
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, dict) and 'state_dict' in obj:
        obj = obj['state_dict']
    elif isinstance(obj, dict) and 'model' in obj:
        obj = obj['model']
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_init', default='ckpts/init_all_v2.pth')
    ap.add_argument('--dinov2', default='ckpts/dinov2_vits14_pretrain.pth')
    ap.add_argument('--dav2', default='ckpts/depth_anything_v2_vits.pth')
    ap.add_argument('--out', default='ckpts/init_all_vits.pth')
    args = ap.parse_args()
    for p in (args.base_init, args.dinov2, args.dav2):
        assert os.path.exists(p), f'missing {p}'

    out = {}

    # 1. DINO detection transformer from the existing init checkpoint
    base = load_state(args.base_init)
    n = 0
    for k, v in base.items():
        if k.startswith(('backbone.', 'dpt.', 'neck.', 'mask_head.')):
            continue
        out[k] = v
        n += 1
    print(f'[dino]   {n} tensors from {args.base_init}')

    # 2. DPT head from Depth-Anything-V2 Small
    da = load_state(args.dav2)
    n = 0
    for k, v in da.items():
        if 'depth_head.' not in k:
            continue
        sub = k.split('depth_head.', 1)[1]
        if sub.startswith('scratch.output_conv2'):
            continue
        out['dpt.' + sub] = v
        n += 1
    print(f'[dpt]    {n} tensors from {args.dav2}')
    for probe in ('dpt.projects.0.weight', 'dpt.scratch.refinenet1.resConfUnit1.conv1.weight'):
        if probe in out:
            print(f'         {probe}: {tuple(out[probe].shape)}')

    # 3. DINOv2 ViT-S/14 backbone
    vit = load_state(args.dinov2)
    n = 0
    for k, v in vit.items():
        if k.startswith('head.') or k == 'mask_token':
            continue
        out['backbone.' + k] = v
        n += 1
    print(f'[vit-s]  {n} tensors from {args.dinov2}')
    if 'backbone.blocks.0.attn.qkv.weight' in out:
        print(f'         backbone.blocks.0.attn.qkv.weight: '
              f'{tuple(out["backbone.blocks.0.attn.qkv.weight"].shape)}')

    torch.save(dict(state_dict=out), args.out)
    print(f'saved {len(out)} tensors -> {args.out}')


if __name__ == '__main__':
    main()
