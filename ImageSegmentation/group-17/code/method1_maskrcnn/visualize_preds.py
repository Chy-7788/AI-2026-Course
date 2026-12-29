#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 COCO 格式的 GT 与预测画在一起，快速看性能。

    python visualize_preds.py --gt annotations/val.json --pred val.segm.json \
        --img-dir rgb/val --n 9 --out vis.png

绿色 = GT 轮廓，红色 = 预测轮廓（只画 score >= --min-score 的）。
选图方式：先用 bbox IoU 给候选图打分（不解码掩码），挑漏检最多的 n 张，
再只对这些图解码掩码绘图。--sample 控制参与打分的图数（默认 300）。
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image

try:
    from pycocotools import mask as maskUtils
    HAVE_PYCO = True
except Exception:
    HAVE_PYCO = False


def rle_decode(s, h, w):
    """纯 Python 的 COCO RLE 解码（pycocotools 不可用时兜底）。"""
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
    m = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in cnts:
        if val:
            m[pos:pos + c] = 1
        pos += c
        val ^= 1
    return m.reshape((h, w), order='F').astype(bool)


def decode(seg):
    if HAVE_PYCO:
        counts = seg['counts']
        if isinstance(counts, str):
            counts = counts.encode()
        return maskUtils.decode({'size': seg['size'], 'counts': counts}).astype(bool)
    return rle_decode(seg['counts'], seg['size'][0], seg['size'][1])


def box_iou(a, b):
    """a: (n,4) xywh, b: (m,4) xywh -> (n,m) IoU"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ua = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - inter
    return inter / np.maximum(ua, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--n', type=int, default=9)
    ap.add_argument('--sample', type=int, default=300, help='参与打分的图片数，0 表示全部')
    ap.add_argument('--min-score', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='vis.png')
    args = ap.parse_args()

    print(f'pycocotools: {"yes" if HAVE_PYCO else "no (fallback)"}')
    gt = json.load(open(args.gt, encoding='utf-8'))
    preds = json.load(open(args.pred, encoding='utf-8'))
    print(f'GT images {len(gt["images"])}, GT anns {len(gt["annotations"])}, preds {len(preds)}')

    gt_by_img, pr_by_img = {}, {}
    for a in gt['annotations']:
        gt_by_img.setdefault(a['image_id'], []).append(a)
    for r in preds:
        if r['score'] >= args.min_score:
            pr_by_img.setdefault(r['image_id'], []).append(r)

    imgs = {im['id']: im for im in gt['images']}
    ids = list(gt_by_img)
    rng = random.Random(args.seed)
    if args.sample and len(ids) > args.sample:
        ids = rng.sample(ids, args.sample)
    print(f'scoring {len(ids)} images with bbox IoU ...')

    scored = []
    for k, iid in enumerate(ids, 1):
        ga = gt_by_img[iid]
        pa = pr_by_img.get(iid, [])
        g = np.array([a['bbox'] for a in ga], dtype=np.float32).reshape(-1, 4)
        p = np.array([r['bbox'] for r in pa], dtype=np.float32).reshape(-1, 4)
        tp = int((box_iou(g, p).max(1) >= 0.5).sum()) if len(g) and len(p) else 0
        scored.append((len(ga) - tp, iid, len(ga), len(pa), tp))
        if k % 100 == 0:
            print(f'  {k}/{len(ids)}')

    scored.sort(reverse=True)
    pick = scored[:args.n]
    print(f'selected: ' + ', '.join(f'{s[1]}(miss {s[0]})' for s in pick))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = min(3, len(pick))
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows), dpi=130)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis('off')

    for ax, (miss, iid, ng, npred, tp) in zip(axes, pick):
        im = imgs[iid]
        img = np.array(Image.open(os.path.join(args.img_dir, os.path.basename(im['file_name']))).convert('RGB'))
        ax.imshow(img)
        for a in gt_by_img.get(iid, []):
            ax.contour(decode(a['segmentation']), [0.5], colors='lime', linewidths=1.2)
        for r in pr_by_img.get(iid, []):
            ax.contour(decode(r['segmentation']), [0.5], colors='red', linewidths=1.0, alpha=.9)
        ax.set_title(f'{os.path.basename(im["file_name"])}\nGT {ng} | Pred {npred} | hit {tp} | miss {miss}',
                     fontsize=8)
        ax.axis('off')

    fig.suptitle(f'green = GT, red = preds (score>={args.min_score}); hit/miss by bbox IoU 0.5', fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches='tight')
    print(f'saved {args.out}  ({len(pick)} images)')


if __name__ == '__main__':
    main()
