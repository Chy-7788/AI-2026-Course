# -*- coding: utf-8 -*-
"""Merge the per-scene test annotation shards into one COCO json.

``prepare_coco.py`` only wrote train/val annotations; the test GT lives in
``annotations/test/*.json.gz``.  This script concatenates them so the test set
can be scored locally exactly like val.

Usage:
    python tools/merge_test_gt.py \
        --shards /data/work/img_seg_datasets/annotations/test \
        --out /data/work/img_seg_datasets/annotations/test_gt.json
"""
import argparse
import glob
import gzip
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', default='/data/work/img_seg_datasets/annotations/test')
    ap.add_argument('--out', default='/data/work/img_seg_datasets/annotations/test_gt.json')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.shards, '*.json.gz')))
    assert files, f'no shards under {args.shards}'
    images, anns, cats = [], [], None
    for f in files:
        with gzip.open(f) as fh:
            d = json.load(fh)
        images.extend(d['images'])
        anns.extend(d.get('annotations', []))
        if cats is None:
            cats = d.get('categories')
    # sanity: unique ids
    img_ids = {im['id'] for im in images}
    ann_ids = {a['id'] for a in anns}
    assert len(img_ids) == len(images), 'duplicate image ids'
    assert len(ann_ids) == len(anns), 'duplicate annotation ids'
    json.dump(dict(images=images, annotations=anns, categories=cats),
              open(args.out, 'w'))
    print(f'{len(files)} shards | {len(images)} images | {len(anns)} annotations -> {args.out}')


if __name__ == '__main__':
    main()
