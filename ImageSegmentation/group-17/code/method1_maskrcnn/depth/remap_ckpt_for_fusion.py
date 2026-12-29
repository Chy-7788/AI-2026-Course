#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 COCO 权重的 backbone.* 改名为 backbone.rgb.*（可选再复制一份给 backbone.dpt.*）。

单分支版本（RGB 分支）：
    python remap_ckpt_for_fusion.py \
        --src /mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_1x_coco.pth \
        --dst /mnt/afs/liuzhaoxu_/ckpts/coco_r50_rgbbranch.pth

双分支版本（RGB + 深度，backbone 权重各复制一份）：
    python remap_ckpt_for_fusion.py \
        --src /mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_swin-t-p4-w7_fpn_1x_coco-*.pth \
        --dst /mnt/afs/liuzhaoxu_/ckpts/swin_t_coco_dual.pth \
        --branch rgb --duplicate dpt

背景：双流结构里两个分支都是子模块（backbone.rgb / backbone.dpt），
而 COCO 权重里的 key 是 backbone.*，不加前缀会被全部跳过。
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--branch', default='rgb', help='主干权重给哪个分支')
    ap.add_argument('--duplicate', default=None,
                    help='再复制一份给这个分支，例如 dpt')
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location='cpu')
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt

    out, moved = {}, 0
    for k, v in sd.items():
        if k.startswith('backbone.'):
            tail = k[len('backbone.'):]
            out[f'backbone.{args.branch}.{tail}'] = v
            if args.duplicate:
                out[f'backbone.{args.duplicate}.{tail}'] = v.clone()
            moved += 1
        else:
            out[k] = v

    torch.save({'state_dict': out, 'meta': ckpt.get('meta', {})}, args.dst)
    branches = args.branch + (f' + {args.duplicate}' if args.duplicate else '')
    print(f'{len(sd)} tensors -> {len(out)} tensors '
          f'({moved} backbone tensors copied to: {branches})')
    print('saved', args.dst)


if __name__ == '__main__':
    main()
