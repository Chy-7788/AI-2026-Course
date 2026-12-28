# -*- coding: utf-8 -*-
"""Merge the Depth-Anything-V2 DPT head into an mmdet init checkpoint.

    python tools/convert_dav2_head.py \
        --init ckpts/init_all.pth \
        --dav2 ckpts/depth_anything_v2_vitb.pth \
        --out  ckpts/init_all_v2.pth

Only ``depth_head.*`` is taken from the DA-V2 file; ``pretrained.*`` (the
DINOv2 encoder) is left untouched.  ``scratch.output_conv2`` (the 1-channel
depth regression head) is dropped because segmentation does not use it.
All other keys keep their exact names, so they load into ``DPTHeadV2`` 1:1.
"""
import argparse

import torch


def load_state(path):
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, dict):
        if 'state_dict' in obj:
            obj = obj['state_dict']
        elif 'model' in obj:          # DA-V2 checkpoints use {'model': ...}
            obj = obj['model']
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default='ckpts/init_all.pth')
    ap.add_argument('--dav2', default='ckpts/depth_anything_v2_vitb.pth')
    ap.add_argument('--out', default='ckpts/init_all_v2.pth')
    args = ap.parse_args()

    sd = load_state(args.init)
    old = [k for k in sd if k.startswith('dpt.')]
    for k in old:
        del sd[k]
    print(f'[init] dropped {len(old)} old dpt.* tensors')

    da = load_state(args.dav2)
    head = {}
    for k, v in da.items():
        if 'depth_head.' not in k:
            continue
        sub = k.split('depth_head.', 1)[1]
        if sub.startswith('scratch.output_conv2'):
            continue
        head['dpt.' + sub] = v
    print(f'[dav2] mapped {len(head)} depth_head tensors -> dpt.*')
    if not head:
        raise SystemExit('no depth_head.* keys found, check the checkpoint')

    sd.update(head)
    torch.save(dict(state_dict=sd), args.out)
    print(f'saved {len(sd)} tensors -> {args.out}')


if __name__ == '__main__':
    main()
