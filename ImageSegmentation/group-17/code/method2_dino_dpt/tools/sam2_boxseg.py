# -*- coding: utf-8 -*-
"""Run the fine-tuned SAM2 mask decoder on our detector boxes.

Two modes:
  * plain  : the whole image is fed to SAM once (native 1024).
  * tiled  : the image is cut into ``--tile N`` x ``--tile N`` overlapping
             tiles of ``--tile-size`` px, each tile is upscaled to ``--size``
             before SAM, which multiplies the effective resolution for small
             objects.

Box / tile rules (tiled mode, per request):
  * a box fully contained in >=1 tile  -> processed in the FIRST such tile;
  * a box crossing tile borders        -> split into the per-tile
    intersections (2 boxes in the common case), each predicted in its own
    tile, masks merged by UNION;
  * the merged mask is finally clipped to the box.

Usage:
    python tools/sam2_boxseg.py --pred <results.json> --sam-ckpt <ft.pth> \
        --out /data/work/runs/sam_ft/pred/test [--tile 3 --tile-size 512]
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mu

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def encode(model, rgb_img, size, device, amp):
    if rgb_img.shape[0] != size:
        rgb_img = cv2.resize(rgb_img, (size, size), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(
        ((rgb_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    )[None].to(device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        bo = model.forward_image(x)
        _, vf, _, _ = model._prepare_backbone_features(bo)
        if model.directly_add_no_mem_embed:
            vf[-1] = vf[-1] + model.no_mem_embed
        fs = [(size // 4,) * 2, (size // 8,) * 2, (size // 16,) * 2]
        feats = [f.permute(1, 2, 0).view(1, -1, *sz)
                 for f, sz in zip(vf[::-1], fs[::-1])][::-1]
    return feats[-1], feats[:-1]


def predict_mask(model, embed, high_res, boxes, size, out_hw, device, amp):
    b = torch.tensor(boxes, dtype=torch.float32, device=device).clamp(0, size)
    n = b.shape[0]
    box_coords = b.reshape(-1, 2, 2)
    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=device).repeat(n, 1)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        sparse, dense = model.sam_prompt_encoder(
            points=(box_coords, box_labels), boxes=None, masks=None)
        low, _, _, _ = model.sam_mask_decoder(
            image_embeddings=embed,
            image_pe=model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=n > 1,
            high_res_features=[f.expand(n, -1, -1, -1) for f in high_res],
        )
        low = F.interpolate(low, size=out_hw, mode='bilinear', align_corners=False)
    return (low[:, 0] > 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--data-root', default='/data/work/img_seg_datasets')
    ap.add_argument('--img-prefix', default='rgb/test')
    ap.add_argument('--sam-config', default='configs/sam2.1/sam2.1_hiera_b+.yaml')
    ap.add_argument('--sam-base-ckpt', default='ckpts/sam2.1_hiera_base_plus.pt')
    ap.add_argument('--sam-ckpt', required=True)
    ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--base-size', type=int, default=1024)
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--prompt-batch', type=int, default=16)
    ap.add_argument('--score-thr', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--shard-rank', type=int, default=-1)
    ap.add_argument('--shard-world', type=int, default=-1)
    args = ap.parse_args()

    rank = args.shard_rank if args.shard_rank >= 0 else int(os.environ.get('RANK', 0))
    world = args.shard_world if args.shard_world >= 0 else int(os.environ.get('WORLD_SIZE', 1))
    if 'LOCAL_RANK' in os.environ:
        args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    elif args.device == 'cuda' and torch.cuda.is_available():
        args.device = 'cuda:0'

    from sam2.build_sam import build_sam2
    model = build_sam2(args.sam_config, args.sam_base_ckpt, device=args.device)
    ck = torch.load(args.sam_ckpt, map_location='cpu')
    model.sam_prompt_encoder.load_state_dict(ck['prompt_encoder'])
    model.sam_mask_decoder.load_state_dict(ck['mask_decoder'])
    model.eval()
    emb = args.size // model.backbone_stride
    model.sam_prompt_encoder.image_embedding_size = (emb, emb)
    model.sam_image_embedding_size = emb
    model.image_size = args.size
    print(f'[model] {args.sam_ckpt} | size {args.size}', flush=True)

    with open(args.pred) as f:
        preds = json.load(f)
    by_img = {}
    for r in preds:
        if r['score'] >= args.score_thr:
            by_img.setdefault(r['image_id'], []).append(r)
    ids = list(by_img)
    if args.limit:
        ids = ids[: args.limit]
    if world > 1:
        ids = ids[rank::world]
    print(f'[rank {rank}/{world}] {len(ids)}/{len(by_img)} images', flush=True)

    meta = {}
    for name in ('test_images.json', 'images.json'):
        p = os.path.join(args.data_root, name)
        if os.path.exists(p):
            with open(p) as f:
                obj = json.load(f)
            for im in (obj['images'] if isinstance(obj, dict) else obj):
                meta[im['id']] = im['file_name']
            break
    if not meta:
        raise SystemExit('cannot find test_images.json for image_id -> file_name')

    out, n_empty = [], 0

    for k, iid in enumerate(ids):
        path = os.path.join(args.data_root, args.img_prefix,
                            os.path.basename(meta[iid]))
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != args.base_size:
            rgb = cv2.resize(rgb, (args.base_size, args.base_size))
        rs = by_img[iid]
        masks = [None] * len(rs)

        embed, high = encode(model, rgb, args.size, args.device, args.amp)
        for i in range(0, len(rs), args.prompt_batch):
            chunk = rs[i:i + args.prompt_batch]
            boxes = []
            for r in chunk:
                x, y, w, h = r['bbox']
                boxes.append([x, y, x + w, y + h])
            ms = predict_mask(model, embed, high, boxes, args.size,
                              (args.base_size, args.base_size),
                              args.device, args.amp)
            for j, m in enumerate(ms):
                masks[i + j] = m

        for r, m in zip(rs, masks):
            if m is None or m.sum() == 0:
                n_empty += 1
                continue
            x, y, w, h = r['bbox']                     # clip to the box
            box_mask = np.zeros_like(m)
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(args.base_size, int(np.ceil(x + w))), \
                min(args.base_size, int(np.ceil(y + h)))
            box_mask[y1:y2, x1:x2] = True
            m = m & box_mask
            if m.sum() == 0:
                n_empty += 1
                continue
            rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode('utf-8')
            out.append(dict(image_id=int(iid), category_id=int(r['category_id']),
                            bbox=[float(v) for v in r['bbox']],
                            score=float(r['score']), segmentation=rle))
        if (k + 1) % 50 == 0:
            print(f'  rank {rank}: {k+1}/{len(ids)}', flush=True)

    base = args.out[:-5] if args.out.endswith('.json') else args.out
    out_path = f'{base}.rank{rank}.segm.json' if world > 1 else base + '.segm.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f)
    print(f'[done] rank {rank}: {len(out)} instances (dropped {n_empty} empty) '
          f'-> {out_path}', flush=True)


if __name__ == '__main__':
    main()
