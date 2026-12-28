#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计各实验配置的参数量（不需 checkpoint）。

    cd /mnt/afs/liuzhaoxu_/mmdetection
    python /mnt/afs/liuzhaoxu_/component-baseline/count_params.py

输出一张 Markdown 表：总参数、可训练参数、各子模块占比。
"""
import os
import sys

from mmengine.config import Config
from mmengine.registry import init_default_scope

init_default_scope('mmdet')
from mmdet.registry import MODELS

CFGS = [
    ('E1 RGB baseline',        'configs/component/mask-rcnn_r50_fpn_1x_component.py'),
    ('E2 深度 4 通道',          'configs/component/mask-rcnn_r50_fpn_d4_component.py'),
    ('E3 深度 4ch @1536',      'configs/component/mask-rcnn_r50_fpn_d4_1536_component.py'),
    ('E4 R101 4 通道',          'configs/component/mask-rcnn_r101_fpn_d4_component.py'),
    ('E5 双流 R50+R18',         'configs/component/mask-rcnn_r50_fpn_mf_component.py'),
    ('E6 双 Swin(hybrid)',      'configs/component/mask-rcnn_swin-t_rgbd_component.py'),
    ('E7 双 Swin(DS/DC+HHA)',   'configs/component/mask-rcnn_swin-t_rgbd_hha_component.py'),
]


def fmt(x):
    return f'{x / 1e6:.2f} M'


def main():
    rows = []
    for name, path in CFGS:
        if not os.path.exists(path):
            print(f'[skip] {path} 不存在', file=sys.stderr)
            continue
        cfg = Config.fromfile(path)
        model = MODELS.build(cfg.model)
        total = sum(p.numel() for p in model.parameters())
        train = sum(p.numel() for p in model.parameters() if p.requires_grad)

        parts = []
        for k, mod in model.named_children():
            n = sum(p.numel() for p in mod.parameters())
            if n:
                parts.append(f'{k}={n / 1e6:.1f}M')
        rows.append((name, total, train, ' '.join(parts)))
        print(f'== {name}', file=sys.stderr)

    print('\n| 实验 | 总参数 | 可训练 | 各模块 |')
    print('|---|---|---|---|')
    for name, total, train, parts in rows:
        print(f'| {name} | {fmt(total)} | {fmt(train)} | {parts} |')


if __name__ == '__main__':
    main()
