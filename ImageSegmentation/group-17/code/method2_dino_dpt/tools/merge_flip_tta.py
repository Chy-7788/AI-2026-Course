# -*- coding: utf-8 -*-
"""Merge original + horizontally-flipped predictions (flip TTA), parallelised.

Steps
  1) un-mirror the flip view  (x' = W - x2, mask flipped back)
  2) match the two views by box IoU (greedy, high score first)
       matched        : mask = union(base, flip), score = max
       base-only      : keep original RLE (no re-encode)
       flip-only      : keep un-mirrored RLE, score * --flip-weight
  3) cap to --max-instances per image by score

Both passes run in a multiprocessing pool (~10x faster than the serial version).
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
from pycocotools import mask as mu

_G = {}


def decode(seg):
    if isinstance(seg['counts'], str):
        seg = {'size': seg['size'], 'counts': seg['counts'].encode()}
    return mu.decode(seg).astype(np.uint8)


def encode(m):
    rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    rle['counts'] = rle['counts'].decode('utf-8')
    return rle


def _unmirror_one(rec):
    W = _G['widths'].get(rec['image_id'], 1024)
    x1, y1, w, h = rec['bbox']
    m = decode(rec['segmentation'])[:, ::-1]
    return dict(image_id=int(rec['image_id']),
                category_id=int(rec['category_id']),
                bbox=[float(W - (x1 + w)), float(y1), float(w), float(h)],
                score=float(rec['score']),
                segmentation=encode(m))


def _merge_one(job):
    iid, brs, frs = job
    if not frs:
        return brs[: _G['max_inst']]
    bxy = np.array([[r['bbox'][0], r['bbox'][1],
                     r['bbox'][0] + r['bbox'][2], r['bbox'][1] + r['bbox'][3]]
                    for r in brs], np.float32)
    fxy = np.array([[r['bbox'][0], r['bbox'][1],
                     r['bbox'][0] + r['bbox'][2], r['bbox'][1] + r['bbox'][3]]
                    for r in frs], np.float32)
    x1 = np.maximum(bxy[:, None, 0], fxy[None, :, 0])
    y1 = np.maximum(bxy[:, None, 1], fxy[None, :, 1])
    x2 = np.minimum(bxy[:, None, 2], fxy[None, :, 2])
    y2 = np.minimum(bxy[:, None, 3], fxy[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_b = ((bxy[:, 2] - bxy[:, 0]) * (bxy[:, 3] - bxy[:, 1]))[:, None]
    area_f = ((fxy[:, 2] - fxy[:, 0]) * (fxy[:, 3] - fxy[:, 1]))[None, :]
    iou = inter / np.maximum(area_b + area_f - inter, 1e-9)

    used = set()
    merged = []
    for i, r in enumerate(brs):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= _G['iou'] and j not in used:
            used.add(j)
            m = decode(r['segmentation']) | decode(frs[j]['segmentation'])
            merged.append(dict(image_id=int(iid),
                               category_id=int(r['category_id']),
                               bbox=[float(v) for v in r['bbox']],
                               score=float(max(r['score'], frs[j]['score'])),
                               segmentation=encode(m)))
        else:
            merged.append(r)                      # keep original RLE
    if not _G['no_add']:
        for j, r in enumerate(frs):
            if j in used:
                continue
            merged.append(dict(image_id=int(iid),
                               category_id=int(r['category_id']),
                               bbox=[float(v) for v in r['bbox']],
                               score=float(r['score'] * _G['flip_weight']),
                               segmentation=r['segmentation']))
    merged.sort(key=lambda x: -x['score'])
    return merged[: _G['max_inst']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--flip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--flip-weight', type=float, default=0.9)
    ap.add_argument('--no-add', action='store_true')
    ap.add_argument('--max-instances', type=int, default=100)
    ap.add_argument('--img-meta',
                    default='/data/work/img_seg_datasets/test_images.json')
    ap.add_argument('--save-flip-unmirrored', default='')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    widths = {}
    if os.path.exists(args.img_meta):
        with open(args.img_meta) as f:
            obj = json.load(f)
        for im in (obj['images'] if isinstance(obj, dict) else obj):
            widths[im['id']] = im.get('width', 1024)

    with open(args.base) as f:
        base = json.load(f)
    with open(args.flip) as f:
        flip = json.load(f)

    _G.update(widths=widths, iou=args.iou, flip_weight=args.flip_weight,
              no_add=args.no_add, max_inst=args.max_instances)

    print(f'[unmirror] {len(flip)} instances (workers={args.workers})', flush=True)
    with mp.Pool(args.workers) as pool:
        unmirrored = pool.map(_unmirror_one, flip, chunksize=512)
    if args.save_flip_unmirrored:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_flip_unmirrored)),
                    exist_ok=True)
        with open(args.save_flip_unmirrored, 'w') as f:
            json.dump(unmirrored, f)
        print(f'[flip] -> {args.save_flip_unmirrored}', flush=True)

    b_by, f_by = {}, {}
    for r in base:
        b_by.setdefault(r['image_id'], []).append(r)
    for r in unmirrored:
        f_by.setdefault(r['image_id'], []).append(r)
    jobs = [(iid, brs, f_by.get(iid, [])) for iid, brs in b_by.items()]
    print(f'[merge] {len(jobs)} images (workers={args.workers})', flush=True)
    with mp.Pool(args.workers) as pool:
        merged = pool.map(_merge_one, jobs, chunksize=16)

    out = [r for chunk in merged for r in chunk]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f)
    print(f'[merge] -> {len(out)} instances -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
