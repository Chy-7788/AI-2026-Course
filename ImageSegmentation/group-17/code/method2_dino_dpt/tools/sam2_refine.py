# -*- coding: utf-8 -*-
"""Refine predicted instance masks with SAM2 (box-prompted).

Takes a COCO results json produced by our detector, re-segments every predicted
box with SAM2, and writes a new results json.  Two modes:

  select  : keep the SAM mask only when it overlaps the original mask enough
            (and its area is sane); otherwise keep the original.  Safe default.
  replace : always use the SAM mask.

Evaluate the output with ``tools/eval_pred.py`` against val/test GT.

Usage:
    python tools/sam2_refine.py \
        --pred /data/work/runs/dino_dpt_v4_depth_s1/pred/test \
        --data-root /data/work/img_seg_datasets --split test \
        --sam-ckpt ckpts/sam2.1_hiera_small.pt \
        --out /data/work/runs/sam2_refine/test \
        --mode select
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from pycocotools import mask as mu


def resolve_pred(path):
    if path.endswith('.json'):
        return path
    cand = path + '.segm.json'
    return cand if os.path.exists(cand) else path


def image_paths(data_root, split):
    if split == 'test':
        meta = json.load(open(os.path.join(data_root, 'test_images.json')))
        if isinstance(meta, dict):
            meta = meta['images']
        return {im['id']: im['file_name'] for im in meta}
    ann = json.load(open(os.path.join(data_root, 'annotations', f'{split}.json')))
    out = {}
    for im in ann['images']:
        fn = im['file_name']
        out[im['id']] = fn if 'rgb/' in fn else f"rgb/{split}/{fn}"
    return out


def decode(seg, h, w):
    rle = dict(size=seg['size'],
               counts=seg['counts'].encode('utf-8') if isinstance(seg['counts'], str)
               else seg['counts'])
    m = mu.decode(rle)
    if m.ndim == 3:
        m = m[:, :, 0]
    return m.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--data-root', default='/data/work/img_seg_datasets')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--sam-ckpt', required=True)
    ap.add_argument('--sam-config', default='configs/sam2.1/sam2.1_hiera_s.yaml')
    ap.add_argument('--out', required=True, help='output dir')
    ap.add_argument('--mode', default='select', choices=['select', 'replace'])
    ap.add_argument('--iou-thr', type=float, default=0.3,
                    help='select mode: min IoU(original, sam) to accept SAM')
    ap.add_argument('--max-area-ratio', type=float, default=5.0)
    ap.add_argument('--score-thr', type=float, default=0.0)
    ap.add_argument('--max-per-img', type=int, default=100)
    ap.add_argument('--limit', type=int, default=0, help='only first N images')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-prompts', action='store_true', default=True,
                    help='一次把所有框送进 mask decoder（更快）')
    ap.add_argument('--no-batch-prompts', dest='batch_prompts',
                    action='store_false')
    args = ap.parse_args()

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    pred_path = resolve_pred(args.pred)
    preds = json.load(open(pred_path))
    print(f'[pred] {pred_path} | {len(preds)} instances')

    paths = image_paths(args.data_root, args.split)
    by_img = {}
    for r in preds:
        if r['score'] < args.score_thr:
            continue
        by_img.setdefault(r['image_id'], []).append(r)

    model = build_sam2(args.sam_config, args.sam_ckpt, device=args.device)
    predictor = SAM2ImagePredictor(model)
    os.makedirs(args.out, exist_ok=True)

    out, n_sam, n_kept, t0 = [], 0, 0, time.time()
    image_ids = sorted(by_img)
    if args.limit:
        image_ids = image_ids[:args.limit]
    for k, iid in enumerate(image_ids):
        rs = sorted(by_img[iid], key=lambda x: -x['score'])[:args.max_per_img]
        p = os.path.join(args.data_root, paths[iid])
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        predictor.set_image(rgb)
        if len(rs) == 0:
            continue
        boxes_np = np.asarray(
            [[x, y, x + w, y + h] for x, y, w, h in (r['bbox'] for r in rs)],
            np.float32)
        if args.batch_prompts:
            bt = torch.as_tensor(boxes_np, dtype=torch.float,
                                 device=predictor.device)
            _, _, _, unnorm_box = predictor._prep_prompts(
                None, None, bt, None, True)
            ms, _, _ = predictor._predict(
                None, None, unnorm_box, None, multimask_output=False)
            sams = ms.float().cpu().numpy()
            if sams.ndim == 4:
                sams = sams[:, 0]
        else:
            sams = np.stack([
                (predictor.predict(box=b, multimask_output=False)[0][0] > 0)
                .astype(np.uint8) for b in boxes_np])
        for idx, r in enumerate(rs):
            orig = decode(r['segmentation'], h, w)
            sam = (sams[idx] > 0).astype(np.uint8)
            if sam.shape != orig.shape:
                sam = cv2.resize(sam, (orig.shape[1], orig.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
            chosen = orig
            if args.mode == 'replace':
                chosen = sam
                n_sam += 1
            else:
                inter = float((sam & orig).sum())
                union = float((sam | orig).sum())
                iou = inter / max(union, 1.0)
                ratio = float(sam.sum()) / max(float(orig.sum()), 1.0)
                if iou >= args.iou_thr and \
                        1.0 / args.max_area_ratio <= ratio <= args.max_area_ratio:
                    chosen = sam
                    n_sam += 1
                else:
                    n_kept += 1
            rle = mu.encode(np.asfortranarray(chosen))
            rle['counts'] = rle['counts'].decode('utf-8')
            out.append(dict(image_id=int(iid),
                            category_id=int(r['category_id']),
                            bbox=[float(v) for v in r['bbox']],
                            score=float(r['score']), segmentation=rle))
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f'  {k+1}/{len(image_ids)} images | {el:.0f}s | '
                  f'{el/(k+1):.2f}s/img | sam {n_sam} kept {n_kept}')

    out_json = os.path.join(args.out, 'refined.segm.json')
    json.dump(out, open(out_json, 'w'))
    print(f'[done] {len(out)} instances -> {out_json} | '
          f'sam-replaced {n_sam} | kept-orig {n_kept} | {(time.time()-t0)/max(len(image_ids),1):.2f}s/img')


if __name__ == '__main__':
    main()
