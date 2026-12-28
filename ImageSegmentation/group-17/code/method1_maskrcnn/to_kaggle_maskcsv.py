#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 mmdet 的 test.segm.json（COCO results，含压缩 RLE）转成比赛要求的 CSV。

每行 PredictionString = 该图实例的 JSON 列表：
    [{"category_id":1,"score":0.99,"segmentation":{"size":[1024,1024],"counts":"..."}}, ...]
每图最多 100 个实例（按 score 降序取），无预测写 []。

用法：
    python to_kaggle_maskcsv.py work_dirs/pred_r50_ep8/test.segm.json submission_ep8.csv \
        --test-meta /mnt/afs/liuzhaoxu_/img_seg_datasets/test_images.json
"""
import argparse
import csv
import json
import os
from collections import defaultdict


def rle_counts(s):
    """解析 COCO 压缩 RLE 字符串 -> 游程数组（含 pycocotools 的 delta 编码）。"""
    cnts = []
    p = 0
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
    return cnts


def mask_area(s):
    """前景像素数 = 奇数位游程之和（第 0 段是背景）。"""
    try:
        return sum(rle_counts(s)[1::2])
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('segm_json', help='mmdet 导出的 test.segm.json')
    ap.add_argument('out_csv', nargs='?', default='submission.csv')
    ap.add_argument('--test-meta', default=None, help='test_images.json，保证 2112 行齐全')
    ap.add_argument('--max-per-img', type=int, default=100, help='比赛限制：每图最多 100 个')
    ap.add_argument('--min-score', type=float, default=0.0)
    ap.add_argument('--min-mask-area', type=int, default=1,
                    help='掩码像素数低于此值的实例会被丢弃（空掩码不被评测接受）')
    ap.add_argument('--max-mask-area', type=int, default=0,
                    help='掩码像素数高于此值的实例会被丢弃；0 表示不丢。'
                         '榜单只算 APs（GT area<1024）时，大目标的预测只会是假阳性')
    args = ap.parse_args()

    with open(args.segm_json, encoding='utf-8-sig') as f:
        results = json.load(f)
    print(f'{len(results)} instances from {args.segm_json}')

    per_img = defaultdict(list)
    n_drop_empty = 0
    n_drop_big = 0
    for r in results:
        if r['score'] < args.min_score:
            continue
        seg = r['segmentation']
        if isinstance(seg, list):          # 万一是多边形格式，这里不做转换，直接报出来
            raise SystemExit('segmentation 是多边形不是 RLE，请确认导出的是 COCO RLE 结果')
        area = mask_area(seg['counts'])
        if area < args.min_mask_area:
            n_drop_empty += 1
            continue
        if args.max_mask_area and area > args.max_mask_area:
            n_drop_big += 1
            continue
        per_img[r['image_id']].append({
            'category_id': int(r.get('category_id', 1)),
            'score': round(float(r['score']), 4),
            'segmentation': {'size': list(seg['size']), 'counts': seg['counts']},
        })

    ids = sorted(per_img)
    if args.test_meta and os.path.exists(args.test_meta):
        with open(args.test_meta, encoding='utf-8') as f:
            ids = [im['id'] for im in json.load(f)['images']]
        # 防止把 val 的预测当成 test 提交（会对不上 id，整表变成 []）
        overlap = len(set(per_img) & set(ids))
        if overlap == 0:
            raise SystemExit(
                f'预测的 image_id 与 {args.test_meta} 完全不匹配 '
                f'（预测 {len(per_img)} 个 id，meta {len(ids)} 个 id）；'
                '这份结果很可能不是 test 集的预测。')
        if overlap < len(ids) * 0.5:
            print(f'[warn] 只有 {overlap}/{len(ids)} 个 test 图像有预测')

    n, n_empty, max_n = 0, 0, 0
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'PredictionString'])
        for iid in ids:
            insts = sorted(per_img.get(iid, []), key=lambda d: -d['score'])[:args.max_per_img]
            n += len(insts)
            n_empty += (len(insts) == 0)
            max_n = max(max_n, len(insts))
            w.writerow([iid, json.dumps(insts, separators=(',', ':'))])

    size_mb = os.path.getsize(args.out_csv) / 1e6
    print(f'wrote {args.out_csv}: {len(ids)} rows, {n} instances, {n_empty} empty rows, '
          f'max {max_n}/img, {size_mb:.1f} MB, dropped empty: {n_drop_empty}, '
          f'dropped big(>{args.max_mask_area}): {n_drop_big}')


if __name__ == '__main__':
    main()
