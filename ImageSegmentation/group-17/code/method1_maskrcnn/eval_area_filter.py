#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在 val 上扫描"按掩码面积过滤预测"的阈值，直接看 segm APs 怎么变。

用法：
    python eval_area_filter.py --gt /mnt/.../annotations/val.json \
                               --pred /mnt/.../val_pred/test.segm.json

输出：每个阈值下的 AP / APs / APm / APl 和保留的实例数。
"""
import argparse
import contextlib
import io
import json
import os
import tempfile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from to_kaggle_maskcsv import mask_area


def evaluate(gt, preds):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False,
                                    encoding='utf-8') as f:
        json.dump(preds, f)
        tmp = f.name
    try:
        dt = gt.loadRes(tmp)
    finally:
        os.unlink(tmp)
    e = COCOeval(gt, dt, 'segm')
    e.evaluate()
    e.accumulate()
    with contextlib.redirect_stdout(io.StringIO()):
        e.summarize()
    return e.stats          # [AP, AP50, AP75, APs, APm, APl, ...]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--thresholds', default='0,512,768,1024,1280,1536,2048,3072')
    ap.add_argument('--min-areas', default='0',
                    help='逗号分隔的最小掩码面积；丢弃面积低于此值的预测（空/极小掩码）')
    args = ap.parse_args()

    gt = COCO(args.gt)
    preds = json.load(open(args.pred, encoding='utf-8'))
    areas = [mask_area(p['segmentation']['counts']) for p in preds]
    print(f'{len(preds)} predictions, mask area: '
          f'min {min(areas)} median {sorted(areas)[len(areas)//2]} max {max(areas)}')
    for lo in (0, 10, 30, 60, 100):
        print(f'  area < {lo}: {sum(a < lo for a in areas)} 个')

    max_list = [int(x) for x in args.thresholds.split(',')]
    min_list = [int(x) for x in args.min_areas.split(',')]

    print('\n| min_area | max_area | 保留实例 | AP | AP50 | AP75 | **APs** '
          '| APm | APl | AR@100 | ARs |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for lo in min_list:
        for t in max_list:
            sub = [p for p, a in zip(preds, areas)
                   if a >= lo and (t <= 0 or a <= t)]
            s = evaluate(gt, sub)
            lo_lab = '0' if lo <= 0 else str(lo)
            t_lab = '不限' if t <= 0 else str(t)
            # stats: [AP, AP50, AP75, APs, APm, APl, AR@1, AR@10, AR@100, ARs, ARm, ARl]
            print(f'| {lo_lab} | {t_lab} | {len(sub)} | {s[0]:.4f} | {s[1]:.4f} | '
                  f'{s[2]:.4f} | **{s[3]:.4f}** | {s[4]:.4f} | {s[5]:.4f} | '
                  f'{s[8]:.4f} | {s[9]:.4f} |')


if __name__ == '__main__':
    main()
