#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 3 通道 stem 的 COCO 权重扩成 4 通道（第 4 通道置 0）。

    python expand_ckpt_4ch.py \
        --src /mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_1x_coco.pth \
        --dst /mnt/afs/liuzhaoxu_/ckpts/mask_rcnn_r50_fpn_4ch.pth

第 4 通道初始化为 0：输入层输出与 3 通道模型完全一致，等价于“从预训练模型原地开始学深度”。
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--key', default='backbone.conv1.weight')
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location='cpu')
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt

    if args.key not in sd:
        raise SystemExit(f'{args.key} 不在权重里，检查 key 名')
    w = sd[args.key]
    if w.shape[1] == 4:
        print('已经是 4 通道，直接保存')
    else:
        sd[args.key] = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
        print(f'{args.key}: {tuple(w.shape)} -> {tuple(sd[args.key].shape)}')

    torch.save({'state_dict': sd, 'meta': ckpt.get('meta', {})}, args.dst)
    print('saved', args.dst)


if __name__ == '__main__':
    main()
