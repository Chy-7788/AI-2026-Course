#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 mmdet/mmengine 训练日志自动生成 Markdown 汇总（可选出曲线图）。

用法（在服务器上）:

    python summarize_run.py --run /mnt/afs/liuzhaoxu_/runs/mmdet_r50
    python summarize_run.py --run /mnt/afs/liuzhaoxu_/runs/mmdet_r50 --out summary.md
    python summarize_run.py --log xx.log --plot curve.png

默认读取 <run>/<时间戳>/*.log 里最新的那个；--run 里没有时间戳目录时直接找 *.log。
"""
import argparse
import glob
import os
import sys
import re
from collections import OrderedDict
from datetime import datetime

TS = re.compile(r'^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}|\d{2}/\d{2} \d{2}:\d{2}:\d{2})')
VAL = re.compile(r'Epoch\(val\)\s*\[\s*(\d+)\]\[\s*\d+/\d+\]\s*(.*)')
TRAIN = re.compile(r'Epoch\(train\)\s*\[\s*(\d+)\]\[\s*(\d+)/(\d+)\]')
KV = re.compile(r'(coco/[A-Za-z0-9_]+):\s*(-?[\d.]+)')
TIME = re.compile(r'\btime:\s*([\d.]+)')
DATA = re.compile(r'\bdata_time:\s*([\d.]+)')


def find_log(run=None, log=None):
    if log:
        return log
    if not run:
        raise SystemExit('需要 --run 或 --log')
    pats = [os.path.join(run, '*', '*.log'), os.path.join(run, '*.log')]
    files = []
    for p in pats:
        files += glob.glob(p)
    if not files:
        raise SystemExit(f'{run} 下没找到 .log')
    return max(files, key=os.path.getmtime)


def parse(path):
    vals, iters, times, datas, stamps = OrderedDict(), [], [], [], []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = TS.match(line)
            if m:
                for fmt in ('%Y/%m/%d %H:%M:%S', '%m/%d %H:%M:%S'):
                    try:
                        stamps.append(datetime.strptime(m.group(1), fmt))
                        break
                    except ValueError:
                        continue
            if 'Epoch(val)' in line:
                mv = VAL.search(line)
                if mv:
                    epoch = int(mv.group(1))
                    d = {k: float(v) for k, v in KV.findall(mv.group(2))}
                    if d:
                        vals[epoch] = d
            elif 'Epoch(train)' in line:
                mt = TRAIN.search(line)
                if mt:
                    iters.append((int(mt.group(2)), int(mt.group(3))))
                t = TIME.search(line)
                if t:
                    times.append(float(t.group(1)))
                dd = DATA.search(line)
                if dd:
                    datas.append(float(dd.group(1)))
    return vals, iters, times, datas, stamps


def fmt(v):
    return '—' if v is None else f'{v:.3f}'


def make_md(path, vals, iters, times, datas, stamps, title):
    epochs = sorted(vals)
    keys = ['coco/segm_mAP', 'coco/segm_mAP_50', 'coco/segm_mAP_75',
            'coco/segm_mAP_s', 'coco/segm_mAP_m', 'coco/segm_mAP_l']
    bkeys = [k.replace('segm', 'bbox') for k in keys]

    def pick(k):
        return [vals[e].get(k) for e in epochs]

    best_ap_ep = max(epochs, key=lambda e: vals[e].get('coco/segm_mAP', -1))
    best_aps_ep = max(epochs, key=lambda e: vals[e].get('coco/segm_mAP_s', -1))

    L = []
    L.append(f'# {title}\n')
    L.append(f'> 数据来源：`{path}`\n')

    L.append('## 训练概况\n')
    L.append('| 项 | 值 |')
    L.append('|---|---|')
    if stamps:
        dur = (stamps[-1] - stamps[0]).total_seconds() / 60
        L.append(f'| 起止 | {stamps[0]:%m-%d %H:%M} → {stamps[-1]:%m-%d %H:%M}（{dur/60:.1f} 小时） |')
    if iters:
        per_ep, total = iters[-1][1], iters[-1][1]
        L.append(f'| 每 epoch 迭代 | {per_ep} |')
        L.append(f'| 完成 epoch | {max(vals) if vals else 0}（共 {per_ep * max(vals) if vals else 0} iter） |')
    if times:
        L.append(f'| iter 时间（日志 time 均值） | {sum(times)/len(times):.3f} s（约 {1/(sum(times)/len(times)):.2f} it/s） |')
    if datas and times:
        L.append(f'| 数据等待占比 | {100*sum(datas)/sum(times):.0f}% |')
    L.append(f'| 验证轮次 | {len(epochs)} 次（epoch {", ".join(map(str, epochs))}） |')
    L.append('')

    def table(title, ks, note=''):
        L.append(f'## {title}\n')
        if note:
            L.append(note + '\n')
        names = {'segm_mAP': 'AP', 'segm_mAP_50': 'AP50', 'segm_mAP_75': 'AP75',
                 'segm_mAP_s': 'APs', 'segm_mAP_m': 'APm', 'segm_mAP_l': 'APl'}
        heads = [names.get(k.split('/')[-1], k.split('/')[-1]) for k in ks]
        L.append('| epoch | ' + ' | '.join(heads) + ' |')
        L.append('|' + '---|' * (len(ks) + 1))
        for e in epochs:
            row = [f'{e}', *(fmt(vals[e].get(k)) for k in ks)]
            if e == best_ap_ep:
                row[0] = f'**{e}**'
            L.append('| ' + ' | '.join(row) + ' |')
        L.append('')

    table('Mask 指标', keys, '带 **粗体** 的是整体 Mask AP 最优的 epoch。')
    table('Box 指标（Kaggle 榜参考）', bkeys)

    L.append('## 关键观察\n')
    if len(epochs) >= 2:
        e0, e1 = epochs[0], epochs[-1]
        ap0, ap1 = vals[e0].get('coco/segm_mAP'), vals[e1].get('coco/segm_mAP')
        s0, s1 = vals[e0].get('coco/segm_mAP_s'), vals[e1].get('coco/segm_mAP_s')
        l0, l1 = vals[e0].get('coco/segm_mAP_l'), vals[e1].get('coco/segm_mAP_l')
        L.append(f'- 整体 Mask AP：epoch {e0} 的 {fmt(ap0)} → epoch {e1} 的 {fmt(ap1)}；'
                 f'峰值在 **epoch {best_ap_ep}（{fmt(vals[best_ap_ep].get("coco/segm_mAP"))}）**。')
        L.append(f'- 小目标 APs：{fmt(s0)} → {fmt(s1)}，'
                 f'峰值在 **epoch {best_aps_ep}（{fmt(vals[best_aps_ep].get("coco/segm_mAP_s"))}）**。')
        if l0 is not None and l1 is not None:
            L.append(f'- 大目标 APl：{fmt(l0)} → {fmt(l1)}（{l1-l0:+.3f}）。')
        if best_ap_ep != best_aps_ep:
            L.append(f'- 注意：整体 AP 与 APs 的最优 epoch 不一致（{best_ap_ep} vs {best_aps_ep}）：'
                     f'`save_best` 若用 `coco/segm_mAP`，选出的不是主指标最优权重。')
    L.append('')
    return '\n'.join(L)


def plot(vals, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f'[skip] 没有 matplotlib：{e}')
        return
    ep = sorted(vals)
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=180)
    labels = {'coco/segm_mAP': 'Mask AP', 'coco/segm_mAP_s': 'APs (small)',
              'coco/segm_mAP_l': 'APl (large)'}
    for k, c, m in [('coco/segm_mAP', '#C44E52', 's'), ('coco/segm_mAP_s', '#55A868', 'o'),
                    ('coco/segm_mAP_l', '#937860', 'v')]:
        ax.plot(ep, [vals[e].get(k) for e in ep], f'{m}-', color=c, label=labels[k])
    ax.set_xticks(ep)
    ax.set_xticklabels([str(e) for e in ep])
    ax.set_xlabel('epoch'); ax.set_ylabel('mask AP'); ax.grid(alpha=.3); ax.legend()
    ax.set_title('Mask AP / APs / APl')
    fig.tight_layout(); fig.savefig(out, bbox_inches='tight')
    print(f'[ok] 曲线图 -> {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', help='work_dir（如 /mnt/.../runs/mmdet_r50）')
    ap.add_argument('--log', help='直接指定 .log')
    ap.add_argument('--out', help='输出 markdown 路径，默认打印到屏幕')
    ap.add_argument('--plot', help='输出曲线 png 路径（可选）')
    ap.add_argument('--title', default='训练汇总')
    args = ap.parse_args()

    path = find_log(args.run, args.log)
    vals, iters, times, datas, stamps = parse(path)
    if not vals:
        raise SystemExit('日志里没解析到 Epoch(val) 行，检查路径是否为训练日志')
    md = make_md(path, vals, iters, times, datas, stamps, args.title)

    if args.plot:
        plot(vals, args.plot)

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(md)
        print(f'[ok] summary -> {args.out}  ({len(md)} chars)')
    else:
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
        print(md)


if __name__ == '__main__':
    main()
