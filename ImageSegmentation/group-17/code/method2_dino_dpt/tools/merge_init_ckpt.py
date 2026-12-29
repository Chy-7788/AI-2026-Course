# -*- coding: utf-8 -*-
"""Merge the four pretrained checkpoints into one mmdet-style init file.

Sources
-------
* DINOv2 ViT-B/14  -> ``backbone.*``
* DINO-R50 COCO    -> ``encoder.* / decoder.* / bbox_head.*`` (cls branches dropped)
* DPT ViT-B ADE20K -> ``dpt.*`` (cls_seg dropped)
* Mask R-CNN COCO  -> ``mask_head.*`` (conv_logits dropped, optional)

Usage:
    python tools/merge_init_ckpt.py --out ckpts/init_all.pth
"""
import argparse
import os

import torch


def load_state(path):
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, dict) and 'state_dict' in obj:
        obj = obj['state_dict']
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dinov2', default='ckpts/dinov2_vitb14.pth')
    parser.add_argument('--dino', default='ckpts/dino_r50_4scale_coco.pth')
    parser.add_argument('--dpt', default='ckpts/dpt_vitb_ade20k.pth')
    parser.add_argument('--mask', default='ckpts/mask_rcnn_r50_coco.pth')
    parser.add_argument('--out', default='ckpts/init_all.pth')
    args = parser.parse_args()

    out = {}

    # 1. DINO detection transformer (backbone / neck / class head excluded)
    dino = load_state(args.dino)
    n_dino = 0
    for k, v in dino.items():
        if k.startswith(('backbone.', 'neck.', 'input_proj.')):
            continue
        if 'cls_branches' in k or 'label_embedding' in k:
            continue
        out[k] = v
        n_dino += 1
    print(f'[dino]   {n_dino} tensors')

    # 2. DPT decoder (dense classification head excluded)
    dpt = load_state(args.dpt)
    n_dpt = 0
    for k, v in dpt.items():
        if not k.startswith('decode_head.'):
            continue
        if 'cls_seg' in k or 'conv_seg' in k:
            continue
        nk = 'dpt.' + k[len('decode_head.'):]
        if nk.startswith('dpt.fusion_blocks.3.'):
            continue  # this implementation only uses 3 fusion blocks
        if '.bn.' in nk:
            # the checkpoint uses BN, this implementation uses GN
            nk = nk.replace('.bn.', '.gn.')
            if any(t in nk for t in ('running_mean', 'running_var',
                                     'num_batches_tracked')):
                continue
        out[nk] = v
        n_dpt += 1
    print(f'[dpt]    {n_dpt} tensors')

    # 3. Mask head (optional, final conv excluded)
    n_mask = 0
    if args.mask and os.path.exists(args.mask) and os.path.getsize(args.mask) > 10**6:
        mask = load_state(args.mask)
        for k, v in mask.items():
            if not k.startswith('roi_head.mask_head.'):
                continue
            if 'conv_logits' in k:
                continue
            out['mask_head.' + k[len('roi_head.mask_head.'):]] = v
            n_mask += 1
    print(f'[mask]   {n_mask} tensors')

    # 4. DINOv2 backbone
    dino_v2 = load_state(args.dinov2)
    n_vit = 0
    for k, v in dino_v2.items():
        if k.startswith('head.') or k == 'mask_token':
            continue
        out['backbone.' + k] = v
        n_vit += 1
    print(f'[dinov2] {n_vit} tensors')

    torch.save(dict(state_dict=out), args.out)
    print(f'saved {len(out)} tensors -> {args.out}')


if __name__ == '__main__':
    main()
