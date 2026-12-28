#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自检：把 GT 掩码按比赛要求的格式写成 CSV，再本地评测，AP 应≈1.0。

    python selfcheck_submission.py --gt annotations/val.json --out gt_sub.csv --eval

若 --eval 报 AP≈1.0，说明「RLE 编码 + CSV 打包」这条链路没问题，
线上分数低就只能是模型泛化问题；若 AP 明显 <1，说明编码/格式有 bug。
"""
import argparse
import csv
import json


def evaluate_csv(csv_path, gt_path):
    """按平台的评测口径（segm AP, maxDets=100）评测一个提交 CSV。"""
    import csv as _csv

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = []
    n_row = n_inst = 0
    with open(csv_path, encoding='utf-8') as f:
        for iid, s in list(_csv.reader(f))[1:]:
            n_row += 1
            for inst in json.loads(s):
                inst = dict(inst)
                inst['image_id'] = int(iid)
                results.append(inst)
                n_inst += 1
    print(f'{csv_path}: {n_row} rows, {n_inst} instances')

    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, 'segm')
    ev.params.maxDets = [1, 10, 100]        # 和平台一致
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print(f'AP={ev.stats[0]:.4f}  AP50={ev.stats[1]:.4f}  '
          f'AP75={ev.stats[2]:.4f}  APs={ev.stats[3]:.4f}  '
          f'APm={ev.stats[4]:.4f}  APl={ev.stats[5]:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', default='gt_sub.csv')
    ap.add_argument('--eval', action='store_true', help='用 pycocotools 本地评测')
    ap.add_argument('--limit', type=int, default=0, help='只用前 N 张图（快速验证）')
    ap.add_argument('--csv-in', default=None,
                    help='直接评测已有的提交 CSV（模拟平台：maxDets=100）')
    args = ap.parse_args()

    if args.csv_in:
        evaluate_csv(args.csv_in, args.gt)
        return

    gt = json.load(open(args.gt, encoding='utf-8'))
    by_img = {}
    for a in gt['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)

    ids = [im['id'] for im in gt['images']]
    if args.limit:
        ids = ids[:args.limit]

    n = 0
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'PredictionString'])
        for iid in ids:
            insts = [{'category_id': int(a['category_id']),
                      'score': 1.0,
                      'segmentation': {'size': list(a['segmentation']['size']),
                                       'counts': a['segmentation']['counts']}}
                     for a in by_img.get(iid, [])]
            n += len(insts)
            w.writerow([iid, json.dumps(insts, separators=(',', ':'))])
    print(f'wrote {args.out}: {len(ids)} rows, {n} instances')

    if not args.eval:
        return

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = []
    for iid, s in list(csv.reader(open(args.out, encoding='utf-8')))[1:]:
        for inst in json.loads(s):
            inst = dict(inst)
            inst['image_id'] = int(iid)
            results.append(inst)

    coco_gt = COCO(args.gt)
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, 'segm')
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print('stats[0] (AP) =', ev.stats[0], ' stats[3] (APs) =', ev.stats[3])


if __name__ == '__main__':
    main()
