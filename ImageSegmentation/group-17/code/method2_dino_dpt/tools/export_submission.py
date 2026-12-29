# -*- coding: utf-8 -*-
"""Convert mmdet ``format_only`` predictions into submission files.

Two output formats are supported:

``--format kaggle`` (default, per the Kaggle competition page)
    ``submission.csv`` with columns ``image_id, PredictionString`` where
    ``PredictionString`` is a JSON list of
    ``{"category_id": int, "score": float,
       "segmentation": {"size": [1024, 1024], "counts": "<compressed RLE>"}}``
    at most ``--max-instances`` entries per image, ``[]`` when empty.

``--format bbox`` (the older box-only leaderboard described in the dataset README)
    ``PredictionString`` is ``score x1 y1 x2 y2 ...``.

In both cases ``submission_masks.json`` (COCO results, used for the offline
mask-AP score) is written as well.

Usage:
    python tools/export_submission.py \
        --pred /data/work/runs/dino_dpt_s0/pred/test \
        --data-root /data/work/img_seg_datasets \
        --out /data/work/runs/dino_dpt_s0/submission
"""
import argparse
import csv
import json
import os

import pycocotools.mask as mask_util


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True,
                        help='outfile_prefix used by CocoMetric')
    parser.add_argument('--data-root', default=None,
                        help='dataset root that contains test_images.json')
    parser.add_argument('--out', required=True, help='output directory')
    parser.add_argument('--format', default='kaggle', choices=['kaggle', 'bbox'],
                        help='PredictionString format (default: kaggle = RLE json)')
    parser.add_argument('--max-instances', type=int, default=100,
                        help='max instances per image (competition limit: 100)')
    parser.add_argument('--score-thr', type=float, default=0.0)
    parser.add_argument(
        '--max-area', type=float, default=0,
        help='drop predictions whose mask area exceeds this (0 = off). '
             'When only small objects are scored, a value of 2048 is safe: '
             'a prediction matching a GT of area<1024 with IoU>=0.5 must '
             'itself have area <= 2*1024.')
    parser.add_argument('--min-area', type=float, default=0)
    parser.add_argument(
        '--with-bbox', action='store_true',
        help='also write the detection bbox into each JSON entry. '
             'The official COCO results format includes it, and pycocotools '
             'uses bbox w*h as the detection area (which decides whether a '
             'large unmatched detection is ignored inside the small range).')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    bbox_path = args.pred + '.bbox.json'
    segm_path = args.pred + '.segm.json'
    if not os.path.exists(segm_path):
        raise FileNotFoundError(
            f'{segm_path} not found, run tools/test.py with '
            f'test_evaluator.format_only=True first')
    # kaggle 格式只需要 segm；bbox 文件可选（SAM 等外部工具只写 segm）
    if os.path.exists(bbox_path):
        bbox_results = load_json(bbox_path)
    elif args.format == 'bbox':
        raise FileNotFoundError(
            f'{bbox_path} not found and --format bbox needs it')
    else:
        bbox_results = []
        print(f'[info] {bbox_path} 不存在，kaggle 格式仅用 segm.json')

    segm_results = load_json(segm_path)

    # 1. mask submission: already COCO results format
    out_segm = os.path.join(args.out, 'submission_masks.json')
    with open(out_segm, 'w') as f:
        json.dump(segm_results, f)
    print(f'[masks] {len(segm_results)} instances -> {out_segm}')

    # 2. image ids
    image_ids = None
    if args.data_root:
        meta = os.path.join(args.data_root, 'test_images.json')
        if os.path.exists(meta):
            meta = load_json(meta)
            if isinstance(meta, dict):
                meta = meta['images']
            image_ids = [im['id'] for im in meta]
        else:
            print(f'[warn] {meta} not found, fall back to ids in predictions')

    source = segm_results if args.format == 'kaggle' else bbox_results
    if image_ids is None:
        image_ids = sorted({r['image_id'] for r in source})

    by_image = {}
    for r in source:
        if r['score'] < args.score_thr:
            continue
        by_image.setdefault(r['image_id'], []).append(r)

    bad_size = 0
    n_empty = 0
    n_large = 0
    out_csv = os.path.join(args.out, 'submission.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['image_id', 'PredictionString'])
        for image_id in image_ids:
            preds = sorted(by_image.get(image_id, []),
                           key=lambda x: -x['score'])
            if args.format == 'kaggle':
                payload = []
                for r in preds:
                    if len(payload) >= args.max_instances:
                        break
                    seg = r['segmentation']
                    if list(seg.get('size', [])) != [1024, 1024]:
                        bad_size += 1
                    # Kaggle rejects instances whose mask has no pixels.
                    try:
                        area = mask_util.area(seg)
                    except Exception:
                        area = 0
                    if area <= 0:
                        n_empty += 1
                        continue
                    if args.max_area and area > args.max_area:
                        n_large += 1
                        continue
                    if args.min_area and area < args.min_area:
                        continue
                    entry = {
                        'category_id': int(r['category_id']),
                        'score': float(r['score']),
                        'segmentation': seg}
                    if args.with_bbox and 'bbox' in r:
                        entry['bbox'] = [float(v) for v in r['bbox']]
                    payload.append(entry)
                text = json.dumps(payload, separators=(',', ':'))
            else:
                parts = []
                for r in preds[:args.max_instances]:
                    x, y, w, h = r['bbox']
                    parts.extend([f"{r['score']:.4f}", f'{x:.1f}', f'{y:.1f}',
                                  f'{x + w:.1f}', f'{y + h:.1f}'])
                text = ' '.join(parts)
            writer.writerow([image_id, text])

    print(f'[csv]   {len(image_ids)} images, format={args.format}, '
          f'max {args.max_instances}/image -> {out_csv}')
    if bad_size:
        print(f'[warn] {bad_size} masks are not 1024x1024')
    if n_empty:
        print(f'[warn] dropped {n_empty} empty masks (Kaggle does not allow them)')
    if n_large:
        print(f'[info] dropped {n_large} masks with area > {args.max_area:g}')
    empty = [i for i in image_ids if i not in by_image]
    if empty:
        print(f'[warn] {len(empty)} images have no detection (empty rows)')


if __name__ == '__main__':
    main()
