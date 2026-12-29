#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 mmdet 导出的 COCO bbox results 转成 Kaggle 提交 CSV。

本比赛的评测脚本是按 **JSON** 解析 PredictionString 的（官方 sample 里空行写的是 "[]"），
所以默认输出 JSON 数组格式：

    image_id,PredictionString
    202310001,"[[0.9998,555.0,432.0,640.4,534.4], ...]"

用法：
    python to_kaggle_csv.py work_dirs/pred/test.bbox.json submission.csv
    python to_kaggle_csv.py xxx.bbox.json out.csv --format plain     # 旧的空格分隔格式
    python to_kaggle_csv.py xxx.bbox.json out.csv --order conf_last  # 若评测要求 x1,y1,x2,y2,conf

注意：最终成绩交的是 test.segm.json（掩码），这个 CSV 只进 Kaggle 框榜。
"""
import argparse
import csv
import json
import os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bbox_json', help='mmdet 导出的 *.bbox.json')
    ap.add_argument('out_csv', nargs='?', default='submission.csv')
    ap.add_argument('--format', choices=['json', 'plain'], default='json',
                    help='json = 该比赛实际要求的格式（默认）；plain = 空格分隔')
    ap.add_argument('--order', choices=['conf_first', 'conf_last'], default='conf_first',
                    help='JSON 里每框 5 个数的顺序，默认 [conf,x1,y1,x2,y2]')
    ap.add_argument('--test-meta', default=None, help='test_images.json，保证行数齐全')
    ap.add_argument('--score-thr', type=float, default=0.001)
    ap.add_argument('--max-per-img', type=int, default=300)
    args = ap.parse_args()

    with open(args.bbox_json, encoding='utf-8-sig') as f:
        results = json.load(f)
    print(f'{len(results)} detections from {args.bbox_json}')

    per_img = defaultdict(list)
    for r in results:
        if r['score'] < args.score_thr:
            continue
        x, y, w, h = r['bbox']
        per_img[r['image_id']].append((r['score'], x, y, x + w, y + h))

    ids = sorted(per_img)
    if args.test_meta and os.path.exists(args.test_meta):
        with open(args.test_meta, encoding='utf-8') as f:
            meta = json.load(f)
        ids = [im['id'] for im in meta['images']]

    n_box, n_empty = 0, 0
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'PredictionString'])
        for iid in ids:
            dets = sorted(per_img.get(iid, []), reverse=True)[:args.max_per_img]
            n_box += len(dets)
            if not dets:
                n_empty += 1
            if args.format == 'json':
                boxes = []
                for sc, x1, y1, x2, y2 in dets:
                    b = ([round(sc, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                         if args.order == 'conf_first'
                         else [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(sc, 4)])
                    boxes.append(b)
                s = json.dumps(boxes, separators=(',', ':'))
            else:
                s = ' '.join(f'{sc:.4f} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f}'
                             for sc, x1, y1, x2, y2 in dets)
            w.writerow([iid, s])

    print(f'wrote {args.out_csv}: {len(ids)} rows, {n_box} boxes, '
          f'{n_empty} empty rows, format={args.format}, order={args.order}')


if __name__ == '__main__':
    main()
