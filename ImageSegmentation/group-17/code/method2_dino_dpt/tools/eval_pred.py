# -*- coding: utf-8 -*-
"""Evaluate a COCO results json against any GT json (val or test).

    python tools/eval_pred.py --pred runs/xxx/pred/test --gt annotations/test_gt.json

``--pred`` may be either a results json or the ``outfile_prefix`` used by
``CocoMetric`` (``*.segm.json`` is appended automatically).
"""
import argparse
import contextlib
import io
import json
import os

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def resolve(path, suffix):
    if path.endswith('.json'):
        return path
    cand = path + suffix
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(f'{cand} not found')


def run(pred_path, gt_path, iou_type, keep_bbox, max_det, img_ids=None):
    pred = json.load(open(pred_path))
    if img_ids is not None:
        pred = [r for r in pred if r['image_id'] in img_ids]
    if not keep_bbox:
        for r in pred:
            r.pop('bbox', None)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(gt_path)
        dt = gt.loadRes(pred)
        ev = COCOeval(gt, dt, iou_type)
        ev.params.maxDets = [max_det] * 3
        if img_ids is not None:
            ev.params.imgIds = sorted(img_ids & set(gt.getImgIds()))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return dict(n=len(pred), AP=s[0], AP50=s[1], AP75=s[2],
                APs=s[3], APm=s[4], APl=s[5])


def show(tag, m):
    print(f'{tag:28s} inst {m["n"]:7d} | AP {m["AP"]:.3f} | AP50 {m["AP50"]:.3f} | '
          f'AP75 {m["AP75"]:.3f} | APs {m["APs"]:.3f} | APm {m["APm"]:.3f} | '
          f'APl {m["APl"]:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--max-det', type=int, default=100)
    ap.add_argument('--suffix', default='.segm.json')
    ap.add_argument('--img-ids-from', default=None,
                    help='只评这个 results json 里出现的图片（用于子集对比）')
    args = ap.parse_args()

    path = resolve(args.pred, args.suffix)
    ids = None
    if args.img_ids_from:
        sub = json.load(open(args.img_ids_from))
        ids = {r['image_id'] for r in sub}
        print(f'[subset] {len(ids)} images from {args.img_ids_from}')
    print(f'[pred] {path}')
    print(f'[gt]   {args.gt}\n')
    show('segm (带 bbox, maxDets=%d)' % args.max_det,
         run(path, args.gt, 'segm', True, args.max_det, ids))
    show('segm (无 bbox, 模拟提交)', run(path, args.gt, 'segm', False, args.max_det, ids))


if __name__ == '__main__':
    main()
