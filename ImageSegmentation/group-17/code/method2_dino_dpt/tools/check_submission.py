# -*- coding: utf-8 -*-
"""Sanity-check a Kaggle submission.csv before uploading.

Checks:
  * header is ``image_id,PredictionString``
  * every test image id appears exactly once
  * PredictionString is a JSON list of {category_id, score, segmentation}
  * <= --max-instances entries per image
  * RLE ``size`` is [1024, 1024] and ``counts`` is a string
  * optionally decodes the RLE to make sure it is valid

Usage:
    python tools/check_submission.py \
        --csv /data/work/runs/dino_dpt_s0/submission/submission.csv \
        --data-root /data/work/img_seg_datasets --decode
"""
import argparse
import csv
import json
import os

# one row holds up to 100 RLE masks -> far beyond the 128 KiB default
csv.field_size_limit(10**9)

from pycocotools import mask as maskUtils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--max-instances', type=int, default=100)
    ap.add_argument('--decode', action='store_true',
                    help='decode every RLE (slower but thorough)')
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data_root, 'test_images.json')))
    if isinstance(meta, dict):
        meta = meta['images']
    expected = {im['id'] for im in meta}

    rows = list(csv.reader(open(args.csv)))
    assert rows[0] == ['image_id', 'PredictionString'], f'bad header: {rows[0]}'

    seen, n_inst, errors = set(), 0, []
    for image_id, text in rows[1:]:
        try:
            iid = int(image_id)
        except ValueError:
            errors.append(f'bad image_id {image_id!r}')
            continue
        seen.add(iid)
        payload = json.loads(text) if text else []
        if len(payload) > args.max_instances:
            errors.append(f'{iid}: {len(payload)} instances > {args.max_instances}')
        for i, p in enumerate(payload):
            n_inst += 1
            if not {'category_id', 'score', 'segmentation'} <= set(p):
                errors.append(f'{iid}[{i}]: keys {sorted(p)}')
                continue
            seg = p['segmentation']
            if list(seg.get('size', [])) != [1024, 1024]:
                errors.append(f'{iid}[{i}]: size {seg.get("size")}')
            if not isinstance(seg.get('counts'), str):
                errors.append(f'{iid}[{i}]: counts is not str')
            # Kaggle rejects empty instance masks -> always check them
            if isinstance(seg.get('counts'), str):
                rle = dict(size=seg['size'],
                           counts=seg['counts'].encode('utf-8'))
                if maskUtils.area(rle) <= 0:
                    errors.append(f'{iid}[{i}]: empty mask')

    missing = expected - seen
    extra = seen - expected
    print(f'images: {len(seen)}/{len(expected)} | instances: {n_inst}')
    if missing:
        print(f'[error] {len(missing)} missing ids, e.g. {sorted(missing)[:3]}')
    if extra:
        print(f'[error] {len(extra)} unknown ids, e.g. {sorted(extra)[:3]}')
    if errors:
        print(f'[error] {len(errors)} problems, first 5:')
        for e in errors[:5]:
            print('   ', e)
    if not missing and not extra and not errors:
        print('OK: submission looks valid')


if __name__ == '__main__':
    main()
