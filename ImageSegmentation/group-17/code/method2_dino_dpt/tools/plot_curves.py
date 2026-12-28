# -*- coding: utf-8 -*-
"""Plot val curves (AP / APs / APl) from one or more mmengine scalars.json.

Usage:
    python tools/plot_curves.py \
        RGB=runs/rgb/20261102_101010/vis_data/scalars.json \
        RGBD=runs/d4/20261102_120000/vis_data/scalars.json \
        --out work_dirs/compare.png

    # bbox instead of segm
    python tools/plot_curves.py ... --metric bbox
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_points(path, prefix):
    rows = [json.loads(line) for line in open(path)]
    pts = []
    for r in rows:
        key = f'{prefix}_mAP'
        if key not in r or 'epoch' not in r:
            continue
        pts.append(dict(epoch=r['epoch'],
                        ap=r[key],
                        aps=r.get(f'{prefix}_mAP_s', float('nan')),
                        apl=r.get(f'{prefix}_mAP_l', float('nan'))))
    pts.sort(key=lambda x: x['epoch'])
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='name=path/to/scalars.json')
    ap.add_argument('--metric', default='segm', choices=['segm', 'bbox'])
    ap.add_argument('--out', default='work_dirs/curves.png')
    args = ap.parse_args()

    prefix = f'coco/{args.metric}'
    runs = []
    for item in args.runs:
        name, _, path = item.partition('=')
        runs.append((name or path, load_points(path, prefix)))

    panels = [('ap', f'{args.metric.upper()} AP (all)'),
              ('aps', f'{args.metric.upper()} APs (small)'),
              ('apl', f'{args.metric.upper()} APl (large)')]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (key, title) in zip(axes, panels):
        for name, pts in runs:
            xs = [p['epoch'] for p in pts]
            ys = [p[key] for p in pts]
            ax.plot(xs, ys, marker='o', label=name)
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.set_ylabel(f'{args.metric} AP')
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print('saved', args.out)


if __name__ == '__main__':
    main()
