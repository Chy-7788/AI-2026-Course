#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把空格分隔的提交 CSV 转成 Kaggle 该比赛要求的 JSON 数组格式。

    python to_kaggle_jsoncsv.py submission_r50_ep8.csv out.csv
    python to_kaggle_jsoncsv.py submission_r50_ep8.csv out.csv --order conf_last

默认输出:  202310001,"[[0.9998,555.0,432.0,640.4,534.4], ...]"
--order conf_last: 202310001,"[[555.0,432.0,640.4,534.4,0.9998], ...]"
"""
import argparse
import csv
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--order', choices=['conf_first', 'conf_last'], default='conf_first')
    ap.add_argument('--min-score', type=float, default=0.0)
    ap.add_argument('--max-per-img', type=int, default=300)
    args = ap.parse_args()

    rows = list(csv.reader(open(args.src, encoding='utf-8')))
    header, body = rows[0], rows[1:]

    out = [header]
    n_box = 0
    for iid, s in body:
        t = [float(x) for x in s.split()]
        boxes = []
        for i in range(0, len(t), 5):
            conf, x1, y1, x2, y2 = t[i:i + 5]
            if conf < args.min_score:
                continue
            b = ([round(conf, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                 if args.order == 'conf_first'
                 else [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(conf, 4)])
            boxes.append(b)
        boxes = boxes[:args.max_per_img]
        n_box += len(boxes)
        out.append([iid, json.dumps(boxes, separators=(',', ':'))])

    with open(args.dst, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(out)
    print(f'{args.dst}: {len(out) - 1} rows, {n_box} boxes, order={args.order}')


if __name__ == '__main__':
    main()
