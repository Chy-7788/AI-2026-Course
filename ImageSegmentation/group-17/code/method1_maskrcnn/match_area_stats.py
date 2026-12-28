#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计"匹配上的预测"与"GT"的掩码面积关系，用于给预测端选一个有理有据的过滤阈值。

思路：
    对每张图，按 score 从高到低贪心匹配（mask IoU > 0.5）。
    只看 GT 属于 small（area < 32² = 1024）的匹配对，
    统计它们的 预测面积 / GT面积 以及 预测面积 的分布。
    预测端的过滤阈值应取"匹配上小 GT 的预测面积"的高分位（如 p99），
    否则会把真实的 TP 误杀。

用法：
    python match_area_stats.py --gt /mnt/.../annotations/val.json \
                               --pred /mnt/.../valpred_r50_1536/val.segm.json
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from pycocotools import mask as maskUtils
from pycocotools.coco import COCO

SMALL = 32 ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--iou-thr', type=float, default=0.5)
    args = ap.parse_args()

    gt = COCO(args.gt)
    preds = json.load(open(args.pred, encoding='utf-8'))

    by_img = defaultdict(list)
    for p in preds:
        by_img[p['image_id']].append(p)
    for v in by_img.values():
        v.sort(key=lambda d: -d['score'])

    ratios_small, areas_small = [], []
    ratios_all, areas_all = [], []
    n_gt_small = n_gt_small_matched = 0

    for img_id, plist in by_img.items():
        ann_ids = gt.getAnnIds(imgIds=[img_id])
        gts = gt.loadAnns(ann_ids)
        if not gts:
            continue
        for g in gts:
            if g['area'] < SMALL:
                n_gt_small += 1

        gt_rles = [maskUtils.frPyObjects(g['segmentation'], *g['segmentation']['size'])
                   if isinstance(g['segmentation'], dict) and isinstance(g['segmentation']['counts'], list)
                   else g['segmentation'] for g in gts]
        gt_rles = [maskUtils.merge(r) if isinstance(r, list) else r for r in gt_rles]
        gt_areas = np.array([g['area'] for g in gts], dtype=np.float32)

        pred_rles, pred_areas = [], []
        for p in plist:
            seg = p['segmentation']
            prle = maskUtils.frPyObjects(seg, *seg['size']) if isinstance(seg['counts'], list) else seg
            if isinstance(prle, list):
                prle = maskUtils.merge(prle)
            pred_rles.append(prle)
            pred_areas.append(float(maskUtils.area(prle)))
        if not pred_rles:
            continue

        iou_mat = np.asarray(maskUtils.iou(pred_rles, gt_rles,
                                           [0] * len(gts)), dtype=np.float32)
        matched = np.zeros(len(gts), dtype=bool)
        for i in range(len(pred_rles)):          # plist 已按 score 降序
            row = iou_mat[i].copy()
            row[matched] = -1
            j = int(np.argmax(row))
            if row[j] <= args.iou_thr:
                continue
            matched[j] = True
            p_area = pred_areas[i]
            ratios_all.append(p_area / max(float(gt_areas[j]), 1.0))
            areas_all.append(p_area)
            if gt_areas[j] < SMALL:
                n_gt_small_matched += 1
                ratios_small.append(p_area / max(float(gt_areas[j]), 1.0))
                areas_small.append(p_area)

    def report(tag, areas, ratios):
        if not areas:
            print(f'{tag}: 无匹配')
            return
        a = np.array(areas)
        r = np.array(ratios)
        print(f'\n[{tag}] 匹配对 {len(a)}')
        print('  预测面积分位: ' + '  '.join(
            f'p{p}={np.percentile(a, p):.0f}' for p in (50, 90, 95, 99)))
        print('  面积比 r=pred/gt: ' + '  '.join(
            f'p{p}={np.percentile(r, p):.2f}' for p in (50, 90, 95, 99)))

    print(f'GT small 数量: {n_gt_small}，其中被匹配: {n_gt_small_matched}')
    report('全部匹配对', areas_all, ratios_all)
    report('GT 为 small 的匹配对', areas_small, ratios_small)

    if areas_small:
        a = np.array(areas_small)
        print('\n建议：预测端过滤阈值取 matched-small 预测面积的 p95~p99，即 '
              f'{np.percentile(a, 95):.0f} ~ {np.percentile(a, 99):.0f}')
        for t in (1024, 1280, 1536, 2048, 3072):
            cov = (a <= t).mean()
            print(f'  阈值 {t}: 覆盖 {cov*100:.1f}% 的 small 匹配对')


if __name__ == '__main__':
    main()
