#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 mmdet 训练日志里画 loss 曲线（无需 tensorboard/wandb）。

    python plot_loss.py --log /mnt/.../20261101_050514.log --out loss.png
    python plot_loss.py --run /mnt/.../runs/mmdet_r50_d4_v3 --out loss.png

会画：total loss + loss_rpn_cls / loss_cls / loss_bbox / loss_mask，横轴是全局 iter，
并用竖线标出 epoch 边界。
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LINE = re.compile(r'Epoch\(train\)\s*\[\s*(\d+)\]\[\s*(\d+)/(\d+)\]')
KVS = re.compile(r'(loss(?:_[a-z_]+)?|lr):\s*([\d.eE+-]+)')


def find_log(run=None, log=None):
    if log:
        return log
    files = glob.glob(os.path.join(run, '*', '*.log')) + glob.glob(os.path.join(run, '*.log'))
    if not files:
        raise SystemExit(f'{run} 下没有 .log')
    return max(files, key=os.path.getmtime)


def parse(path):
    keys = ['loss', 'loss_rpn_cls', 'loss_cls', 'loss_bbox', 'loss_mask', 'lr']
    xs = {k: [] for k in keys}
    iters, epochs = [], []
    n_per_epoch = None
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            ep, it, tot = int(m.group(1)), int(m.group(2)), int(m.group(3))
            n_per_epoch = tot
            for k, v in KVS.findall(line):
                if k in xs:
                    xs[k].append(float(v))
                    if k == 'loss':
                        iters.append((ep - 1) * tot + it)
                        epochs.append(ep)
    return xs, iters, epochs, n_per_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run')
    ap.add_argument('--log')
    ap.add_argument('--out', default='loss.png')
    ap.add_argument('--smooth', type=int, default=5, help='移动平均窗口，0 表示不平滑')
    args = ap.parse_args()

    path = find_log(args.run, args.log)
    xs, iters, epochs, npe = parse(path)
    print(f'{path}: {len(iters)} loss points, {max(epochs) if epochs else 0} epochs')

    def smooth(y, w):
        if not w or w <= 1 or len(y) < w:
            return y
        out, acc = [], 0.0
        for i, v in enumerate(y):
            acc += v
            if i >= w:
                acc -= y[i - w]
            out.append(acc / min(i + 1, w))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), dpi=160)
    ax = axes[0]
    ax.plot(iters, xs['loss'], color='#BBBBBB', lw=0.8, label='loss (raw)')
    ax.plot(iters, smooth(xs['loss'], args.smooth), color='#C44E52', lw=1.6, label=f'loss (ma{args.smooth})')
    ax.set_xlabel('iter'); ax.set_ylabel('total loss'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title('Training loss')

    ax = axes[1]
    for k, c in [('loss_rpn_cls', '#4C72B0'), ('loss_cls', '#55A868'),
                 ('loss_bbox', '#8172B2'), ('loss_mask', '#937860')]:
        if xs[k]:
            ax.plot(iters, smooth(xs[k], args.smooth), lw=1.3, color=c, label=k)
    ax.set_xlabel('iter'); ax.set_ylabel('component loss'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title('Loss components')

    if npe:
        for ax in axes:
            for e in range(1, (max(epochs) if epochs else 1) + 1):
                ax.axvline(e * npe, color='gray', ls=':', lw=0.4, alpha=.5)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches='tight')
    print('saved', args.out)


if __name__ == '__main__':
    main()
