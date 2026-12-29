#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 val / test 预测的统计特征，判断是否存在明显域偏移。

    python compare_pred_stats.py --val-pred val.segm.json --test-pred test.segm.json \
        --val-gt annotations/val.json
"""
import argparse
import json
from collections import Counter

import numpy as np


def rle_area(s):
    cnts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return sum(cnts[1::2])


def stats(name, pred_path, gt_path=None):
    preds = json.load(open(pred_path, encoding='utf-8'))
    per_img = Counter(r['image_id'] for r in preds)
    scores = np.array([r['score'] for r in preds], dtype=np.float32)
    areas = np.array([rle_area(r['segmentation']['counts']) for r in preds], dtype=np.float32)

    print(f'\n=== {name} ===')
    print(f'images with preds : {len(per_img)}')
    print(f'instances         : {len(preds)}  ({len(preds)/max(len(per_img),1):.1f}/img)')
    print(f'score  p10/p50/p90: {np.percentile(scores,10):.3f} / '
          f'{np.percentile(scores,50):.3f} / {np.percentile(scores,90):.3f}')
    print(f'area   p10/p50/p90: {np.percentile(areas,10):.0f} / '
          f'{np.percentile(areas,50):.0f} / {np.percentile(areas,90):.0f}')
    print(f'small (<1024 px)  : {100*(areas<1024).mean():.1f}%')
    print(f'medium(1024-9216) : {100*((areas>=1024)&(areas<9216)).mean():.1f}%')
    print(f'large (>=9216)    : {100*(areas>=9216).mean():.1f}%')

    if gt_path:
        gt = json.load(open(gt_path, encoding='utf-8'))
        g_areas = np.array([a['area'] for a in gt['annotations']], dtype=np.float32)
        print(f'[GT] instances    : {len(g_areas)}  ({len(g_areas)/len(gt["images"]):.1f}/img)')
        print(f'[GT] area p10/p50 : {np.percentile(g_areas,10):.0f} / {np.percentile(g_areas,50):.0f}')
        print(f'[GT] small (<1024): {100*(g_areas<1024).mean():.1f}%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-pred', required=True)
    ap.add_argument('--test-pred', required=True)
    ap.add_argument('--val-gt', default=None)
    args = ap.parse_args()
    stats('val', args.val_pred, args.val_gt)
    stats('test', args.test_pred)


if __name__ == '__main__':
    main()
