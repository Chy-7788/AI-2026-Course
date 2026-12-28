#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把逐场景的 COCO 分片（json.gz）合并成 mmdetection 能直接读的单文件 COCO json。

用法（--root 指到数据集即可，脚本会自动找 rgb/ depth/ annotations/ test_images.json）:

    python prepare_coco.py --root /data/component
    python prepare_coco.py --root /data/component --splits test      # 只补 test.json
    python prepare_coco.py --root /data/component --limit 20         # 小样本调试

产物（默认写到 <数据目录>/annotations/）:
    train.json   14,432 图 / 448,469 实例 / ~250 MB
    val.json      2,584 图 /  73,421 实例 / ~42 MB
    test.json     2,112 图（annotations 为空，只用于推理出提交文件）

做三件事:
  1. 合并分片；
  2. 丢掉用不到的字段（camera / support_rle / model_ids / instance_id ...），json 小一个量级；
  3. file_name 改成纯文件名（配合 data_prefix=dict(img='rgb/train/')）。
"""
import argparse
import glob
import gzip
import json
import os
from collections import Counter


def find_data_dir(root):
    """rgb/ depth/ annotations/ 所在目录（兼容 <root>/ 与 <root>/blender/ 两种布局）。"""
    for cand in (root, os.path.join(root, 'blender')):
        if os.path.isdir(os.path.join(cand, 'annotations')) and \
                os.path.isdir(os.path.join(cand, 'rgb')):
            return cand
    raise SystemExit(f'在 {root} 和 {root}/blender 下都没找到 rgb/ + annotations/')


def find_test_meta(root, data_dir):
    cands = [os.path.join(p, 'test_images.json')
             for p in (root, data_dir, os.path.dirname(root.rstrip('/\\')))]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def slim_image(im):
    return {
        'id': im['id'],
        'file_name': os.path.basename(im['file_name']),
        'height': im['height'],
        'width': im['width'],
    }


def slim_ann(a):
    return {
        'id': a['id'],
        'image_id': a['image_id'],
        'category_id': a['category_id'],
        'segmentation': a['segmentation'],
        'area': a['area'],
        'bbox': a['bbox'],
        'iscrowd': a.get('iscrowd', 0),
    }


def dump(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, separators=(',', ':'))
    os.replace(tmp, path)
    print(f'  -> {path}  {os.path.getsize(path) / 1e6:.1f} MB')


def merge_split(split_dir, limit=None):
    shards = sorted(glob.glob(os.path.join(split_dir, '*.json.gz')))
    if limit:
        shards = shards[:limit]
    images, anns, cats = [], [], None
    for i, p in enumerate(shards):
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            d = json.load(f)
        if cats is None:
            cats = d['categories']
        images.extend(slim_image(im) for im in d['images'])
        anns.extend(slim_ann(a) for a in d['annotations'])
        if (i + 1) % 500 == 0:
            print(f'    {i + 1}/{len(shards)} shards ...')
    return images, anns, cats


def report(name, images, anns):
    img_ids = {im['id'] for im in images}
    per_img = Counter(a['image_id'] for a in anns)
    bad = sum(1 for a in anns if a['image_id'] not in img_ids)
    print(f'  {name}: images={len(images)}  anns={len(anns)}  '
          f'anns/img={len(anns) / max(len(images), 1):.2f}')
    print(f'    images with 0 ann: {sum(1 for i in img_ids if per_img[i] == 0)}'
          f'   orphan anns: {bad}')
    if anns:
        areas = sorted(a['area'] for a in anns)
        n = len(areas)
        print(f'    area px: p10={areas[n // 10]:.0f} median={areas[n // 2]:.0f} '
              f'p90={areas[9 * n // 10]:.0f}  '
              f'small(<32^2)={sum(a < 1024 for a in areas) / n:.1%}')
    assert len(img_ids) == len(images), 'duplicate image id!'
    assert len({a['id'] for a in anns}) == len(anns), 'duplicate ann id!'
    assert bad == 0, 'annotations referencing missing images!'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='数据集根目录（含 rgb/ depth/ annotations/，或含 blender/）')
    ap.add_argument('--out', default=None, help='输出目录，默认 <数据目录>/annotations')
    ap.add_argument('--splits', default='train,val,test')
    ap.add_argument('--limit', type=int, default=0, help='每个 split 只取前 N 个分片（调试用）')
    args = ap.parse_args()

    data_dir = find_data_dir(os.path.abspath(args.root))
    out = args.out or os.path.join(data_dir, 'annotations')
    os.makedirs(out, exist_ok=True)
    print(f'data dir : {data_dir}\noutput   : {out}\n')

    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    cats = None
    for split in ('train', 'val'):
        if split not in splits:
            continue
        sdir = os.path.join(data_dir, 'annotations', split)
        if not os.path.isdir(sdir):
            print(f'[skip] {sdir} 不存在')
            continue
        print(f'[{split}] merging {len(glob.glob(os.path.join(sdir, "*.json.gz")))} shards')
        images, anns, cats = merge_split(sdir, args.limit or None)
        report(split, images, anns)
        dump({'images': images, 'annotations': anns, 'categories': cats},
             os.path.join(out, f'{split}.json'))

    if 'test' in splits:
        meta_path = find_test_meta(os.path.abspath(args.root), data_dir)
        if not meta_path:
            print('[skip] 没找到 test_images.json')
        else:
            print(f'[test] {meta_path}')
            with open(meta_path, encoding='utf-8') as f:
                meta = json.load(f)
            test_imgs = [{'id': im['id'],
                          'file_name': os.path.basename(im['file_name']),
                          'height': im['height'], 'width': im['width']}
                         for im in meta['images']]
            cats = meta.get('categories', cats)
            print(f'  test: images={len(test_imgs)}')
            dump({'images': test_imgs, 'annotations': [], 'categories': cats},
                 os.path.join(out, 'test.json'))

    print('\nDone.')


if __name__ == '__main__':
    main()
