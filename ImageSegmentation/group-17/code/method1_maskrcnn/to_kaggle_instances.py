#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 COCO results（mmdet 导出的 test.bbox.json / test.segm.json）转成
Kaggle 提交 CSV —— PredictionString 是该图实例对象组成的 JSON 列表。

    python to_kaggle_instances.py test.bbox.json submission.csv
    python to_kaggle_instances.py test.segm.json submission.csv --with-segm

每行形如：
    202310001,"[{""category_id"":1,""bbox"":[555.0,432.0,85.4,102.4],""score"":0.9998}, ...]"
"""
import argparse
import csv
import json
import os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('coco_json', help='mmdet 导出的 *.bbox.json 或 *.segm.json')
    ap.add_argument('out_csv', nargs='?', default='submission.csv')
    ap.add_argument('--with-segm', action='store_true',
                    help='把 segmentation(RLE) 一并写入（若评测要求掩码字段）')
    ap.add_argument('--bbox-xyxy', action='store_true',
                    help='bbox 用 [x1,y1,x2,y2] 而不是 COCO 的 [x,y,w,h]')
    ap.add_argument('--test-meta', default=None)
    ap.add_argument('--min-score', type=float, default=0.001)
    ap.add_argument('--max-per-img', type=int, default=300)
    args = ap.parse_args()

    with open(args.coco_json, encoding='utf-8-sig') as f:
        results = json.load(f)
    print(f'{len(results)} detections from {args.coco_json}')

    per_img = defaultdict(list)
    for r in results:
        if r['score'] < args.min_score:
            continue
        x, y, w, h = r['bbox']
        box = [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)] if args.bbox_xyxy \
            else [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]
        inst = {'category_id': int(r.get('category_id', 1)),
                'bbox': box,
                'score': round(float(r['score']), 4)}
        if args.with_segm and 'segmentation' in r:
            inst['segmentation'] = r['segmentation']
        per_img[r['image_id']].append(inst)

    ids = sorted(per_img)
    if args.test_meta and os.path.exists(args.test_meta):
        with open(args.test_meta, encoding='utf-8') as f:
            ids = [im['id'] for im in json.load(f)['images']]

    n, n_empty = 0, 0
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'PredictionString'])
        for iid in ids:
            insts = sorted(per_img.get(iid, []), key=lambda d: -d['score'])[:args.max_per_img]
            n += len(insts)
            n_empty += (len(insts) == 0)
            w.writerow([iid, json.dumps(insts, separators=(',', ':'))])

    print(f'wrote {args.out_csv}: {len(ids)} rows, {n} instances, {n_empty} empty rows, '
          f'with_segm={args.with_segm}, xyxy={args.bbox_xyxy}')


if __name__ == '__main__':
    main()
