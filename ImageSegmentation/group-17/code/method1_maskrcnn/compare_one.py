#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""同一张图上对比两个模型的预测（例如 RGB vs RGB-D）。

    python compare_one.py --gt annotations/val.json \
        --pred-a valpred_ep24/val.segm.json --label-a "RGB" \
        --pred-b valpred_d4/val.segm.json   --label-b "RGB-D" \
        --img-dir rgb/val --out cmp.jpg

默认自动挑"两个模型漏检差最大"的图；也可以 --image-id 指定。
三栏：GT / 模型A / 模型B，绿=GT 轮廓，红=预测轮廓。
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

try:
    from pycocotools import mask as maskUtils
    HAVE_PYCO = True
except Exception:
    HAVE_PYCO = False


def rle_decode(s, h, w):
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
    m = np.zeros(h * w, np.uint8)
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
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, aw, ah = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum((ax1 + aw)[:, None], (bx1 + bw)[None, :])
    iy2 = np.minimum((ay1 + ah)[:, None], (by1 + bh)[None, :])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ua = (aw * ah)[:, None] + (bw * bh)[None, :] - inter
    return inter / np.maximum(ua, 1e-6)


def index(pred_path, min_score):
    out = {}
    for r in json.load(open(pred_path, encoding='utf-8')):
        if r['score'] >= min_score:
            out.setdefault(r['image_id'], []).append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pred-a', required=True)
    ap.add_argument('--pred-b', required=True)
    ap.add_argument('--label-a', default='A')
    ap.add_argument('--label-b', default='B')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--image-id', type=int, default=None)
    ap.add_argument('--file', default=None, help='按文件名子串选图，如 0202201')
    ap.add_argument('--min-score', type=float, default=0.3)
    ap.add_argument('--out', default='compare_one.jpg')
    args = ap.parse_args()

    gt = json.load(open(args.gt, encoding='utf-8'))
    by_img = {}
    for a in gt['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    imgs = {im['id']: im for im in gt['images']}

    A = index(args.pred_a, args.min_score)
    B = index(args.pred_b, args.min_score)

    def miss_of(iid, P):
        ga = by_img.get(iid, [])
        pa = P.get(iid, [])
        g = np.array([a['bbox'] for a in ga], dtype=np.float32).reshape(-1, 4)
        p = np.array([r['bbox'] for r in pa], dtype=np.float32).reshape(-1, 4)
        tp = int((box_iou(g, p).max(1) >= 0.5).sum()) if len(g) and len(p) else 0
        return len(ga) - tp, len(ga), len(pa), tp

    if args.image_id is not None:
        iid = args.image_id
    elif args.file is not None:
        cands = [k for k, im in imgs.items() if args.file in im['file_name']]
        cands = [k for k in cands if k in by_img] or cands
        if not cands:
            raise SystemExit(f'没有文件名包含 {args.file!r} 的图')
        iid = sorted(cands)[0]
        print(f'matched {len(cands)} image(s) by --file {args.file!r}')
    else:
        best, iid = -1, None
        for k in by_img:
            ma = miss_of(k, A)[0]
            mb = miss_of(k, B)[0]
            if abs(ma - mb) > best:
                best, iid = abs(ma - mb), k
    print('image_id:', iid, '| file:', imgs[iid]['file_name'])

    img = np.array(Image.open(os.path.join(args.img_dir, os.path.basename(imgs[iid]['file_name']))).convert('RGB'))
    h, w = img.shape[:2]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    panels = [('GT (green)', None, 'lime'),
              (f'{args.label_a} (red)', A, 'red'),
              (f'{args.label_b} (blue)', B, 'deepskyblue')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=150)
    for ax, (name, P, color) in zip(axes, panels):
        ax.imshow(img)
        for a in by_img.get(iid, []):
            ax.contour(decode(a['segmentation']), [0.5], colors='lime', linewidths=1.3)
        if P is not None:
            for r in P.get(iid, []):
                ax.contour(decode(r['segmentation']), [0.5], colors=color, linewidths=1.1)
            miss, ng, npred, tp = miss_of(iid, P)
            title = f'{name}\nGT {ng} | Pred {npred} | hit {tp} | miss {miss}'
        else:
            miss, ng, npred, tp = miss_of(iid, {})
            title = f'GT only ({ng} instances)'
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    fig.suptitle(os.path.basename(imgs[iid]['file_name']), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out, bbox_inches='tight')
    print('saved', args.out)


if __name__ == '__main__':
    main()
