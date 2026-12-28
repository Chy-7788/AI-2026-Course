# -*- coding: utf-8 -*-
"""按"图中 small 实例数量"加权的采样器 —— 让模型多见到小目标密集的图。

用法（config 里）：
    train_dataloader = dict(
        sampler=dict(type='SmallObjWeightedSampler', alpha=1.0, shuffle=True))

权重:
    w_i = 1 + alpha * (n_small_i / mean_n_small)
    alpha=0    → 退化为普通均匀采样
    alpha=1    → 小目标多的图被抽到的概率翻倍左右

放置：
    cp depth/size_aware_sampler.py <mmdet>/mmdet/datasets/
    并在 <mmdet>/mmdet/datasets/__init__.py 末尾加：
        from .size_aware_sampler import SmallObjWeightedSampler
"""
import numpy as np

try:
    from mmengine.dataset import DefaultSampler
except ImportError:                                   # mmengine 旧版本
    from mmengine.dataset.sampler import DefaultSampler

# 采样器的注册表在不同版本里位置不同，两个都试一遍
_DATA_SAMPLERS = None
for _modname in ('mmdet.registry', 'mmengine.registry'):
    try:
        _mod = __import__(_modname, fromlist=['DATA_SAMPLERS'])
        _DATA_SAMPLERS = getattr(_mod, 'DATA_SAMPLERS')
        break
    except (ImportError, AttributeError):
        continue

SMALL = 32 ** 2


class SmallObjWeightedSampler(DefaultSampler):
    """带放回的加权采样：小目标多的图出现频率更高。"""

    def __init__(self, dataset, alpha=1.0, small_area=SMALL,
                 temperature=1.0, ratio_cap=3.0, **kwargs):
        super().__init__(dataset, **kwargs)
        self.alpha = alpha
        self.ratio_cap = ratio_cap
        self.dataset_len = len(dataset)

        counts = np.zeros(self.dataset_len, dtype=np.float64)
        # mmdet 的 CocoDataset 是懒加载的：self.coco 要等第一次 __getitem__
        # 才建立，所以这里先强制 full_init()；仍拿不到就直接读 ann_file。
        try:
            if hasattr(dataset, 'full_init'):
                dataset.full_init()
        except Exception as e:                     # noqa: BLE001
            print(f'[warn] full_init 失败: {e}')

        coco = getattr(dataset, 'coco', None)
        if coco is None:
            ann_file = getattr(dataset, 'ann_file', None)
            if ann_file:
                from pycocotools.coco import COCO
                coco = COCO(ann_file)

        if coco is not None:
            per_img = {}
            for ann in coco.anns.values():
                if ann.get('area', 0) < small_area:
                    per_img[ann['image_id']] = per_img.get(ann['image_id'], 0) + 1
            # 索引 → image_id 的映射：优先用数据集自己的 data_infos（顺序绝对一致）
            data_infos = getattr(dataset, 'data_infos', None)
            if data_infos:
                for i, info in enumerate(data_infos[:self.dataset_len]):
                    counts[i] = per_img.get(int(info['img_id']), 0)
            else:
                # mmdet 的包装层用 get_img_ids()，原生 pycocotools 用 getImgIds()
                if hasattr(coco, 'get_img_ids'):
                    img_ids = coco.get_img_ids()
                else:
                    img_ids = sorted(coco.getImgIds())
                for i, img_id in enumerate(img_ids[:self.dataset_len]):
                    counts[i] = per_img.get(img_id, 0)
        else:
            print('[warn] 拿不到 COCO 标注，退化为均匀采样')

        mean = counts.mean() if counts.mean() > 0 else 1.0
        ratio = np.minimum((counts / mean) ** temperature, self.ratio_cap)
        w = 1.0 + self.alpha * ratio
        w = np.maximum(w, 1e-6)
        self.weights = w / w.sum()

        print(f'[SmallObjWeightedSampler] alpha={alpha} cap={ratio_cap} '
              f'小目标/图: mean={mean:.1f} max={counts.max():.0f} '
              f'| 权重范围 {self.weights.min()*self.dataset_len:.2f}~'
              f'{self.weights.max()*self.dataset_len:.2f}x')

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idxs = rng.choice(self.dataset_len, size=self.dataset_len,
                          replace=True, p=self.weights)
        if self.world_size > 1:                       # DDP：各 rank 切分
            idxs = np.array_split(idxs, self.world_size)[self.rank]
        return iter(idxs.tolist())


if _DATA_SAMPLERS is not None:
    _DATA_SAMPLERS.register_module(module=SmallObjWeightedSampler, force=True)
else:
    print('[warn] 找不到 DATA_SAMPLERS 注册表，%s 未注册' % 'SmallObjWeightedSampler')
