# -*- coding: utf-8 -*-
"""Build the v7 init checkpoint from Depth-Anything-V2 (backbone + DPT).

v7 differences vs the older inits:
  * backbone.* comes from the DINOv2 encoder that DA-V2 **fine-tuned** on
    depth (``pretrained.*``), not the vanilla DINOv2 weights;
  * dpt.* comes from the same DA-V2 DPT head (``output_conv2`` dropped);
  * the DINO detection head is NOT included: v7 halves its FFN width
    (2048 -> 1024), so the old tensors cannot be reused anyway.

Usage:
    python tools/merge_init_v7.py \
        --dav2 ckpts/depth_anything_v2_vitb.pth \
        --out  ckpts/init_all_v7.pth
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
    ap.add_argument('--dav2', default='ckpts/depth_anything_v2_vitb.pth')
    ap.add_argument('--out', default='ckpts/init_all_v7.pth')
    args = ap.parse_args()
    assert os.path.exists(args.dav2), args.dav2

    da = load_state(args.dav2)
    out = {}

    # 1. backbone: DA-V2 fine-tuned DINOv2 encoder
    n = 0
    for k, v in da.items():
        if not k.startswith('pretrained.'):
            continue
        sub = k[len('pretrained.'):]
        if sub == 'mask_token':
            continue
        out['backbone.' + sub] = v
        n += 1
    print(f'[backbone] {n} tensors from {args.dav2} (DA-V2 fine-tuned DINOv2)')

    # 2. DPT head
    n = 0
    for k, v in da.items():
        if 'depth_head.' not in k:
            continue
        sub = k.split('depth_head.', 1)[1]
        if sub.startswith('scratch.output_conv2'):
            continue
        out['dpt.' + sub] = v
        n += 1
    print(f'[dpt]      {n} tensors')

    torch.save(dict(state_dict=out), args.out)
    print(f'saved {len(out)} tensors -> {args.out}')


if __name__ == '__main__':
    main()
