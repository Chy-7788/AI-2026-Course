# -*- coding: utf-8 -*-
"""RGB-D 数据管道：深度读取 transform + 支持 4 通道的 data preprocessor。

放置（二选一）：

A. 复制进 mmdet 包（推荐）：
   cp load_rgbd.py  <mmdet>/mmdet/datasets/transforms/
   然后在 <mmdet>/mmdet/datasets/transforms/__init__.py 末尾加一行：
       from .load_rgbd import LoadDepthFromFile, DetDataPreprocessor4

B. custom_imports（若仓库根目录能被 import 到）：
   custom_imports = dict(imports=['component_depth.load_rgbd'], allow_failed_imports=False)

为什么需要 DetDataPreprocessor4：
mmengine 的 DetDataPreprocessor 断言 len(mean) in (1, 3)，不支持 4 通道。
子类把 mean/std 传 None 给父类（跳过断言与父类归一化），再自己做 4 通道归一化。
"""
import os

import cv2
import numpy as np
import torch
from mmcv.transforms import BaseTransform

from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.registry import MODELS, TRANSFORMS


@TRANSFORMS.register_module()
class LoadDepthFromFile(BaseTransform):
    """读取同名 uint16 深度图，逐图归一化后作为第 4 通道拼到 BGR 后面。

    归一化：按有效像素（>0）的 1%/99% 分位裁剪到 [0,1]，无效码（0）置 0，
    再乘 255 变成 uint8，与 RGB 同量级。
    """

    def __init__(self,
                 rgb_token='rgb',
                 depth_token='depth',
                 percentiles=(1, 99),
                 scale_255=True,
                 backend_args=None):
        super().__init__()
        self.rgb_token = f'/{rgb_token}/'
        self.depth_token = f'/{depth_token}/'
        self.percentiles = percentiles
        self.scale_255 = scale_255

    def transform(self, results: dict) -> dict:
        img = results['img']
        img_path = results['img_path']

        depth_path = img_path.replace(self.rgb_token, self.depth_token)
        if depth_path == img_path:      # 路径里没有 /rgb/，按同级目录推导
            parent = os.path.dirname(os.path.dirname(img_path))
            depth_path = os.path.join(parent, self.depth_token.strip('/'),
                                      os.path.basename(img_path))

        d = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if d is None:
            raise FileNotFoundError(f'read depth failed: {depth_path}')
        d = d.astype(np.float32)

        valid = d > 0
        if valid.any():
            lo, hi = np.percentile(d[valid], self.percentiles)
            dn = np.clip((d - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        else:
            dn = np.zeros_like(d)
        dn[~valid] = 0.0

        d8 = (dn * (255.0 if self.scale_255 else 1.0)).astype(np.uint8)[..., None]
        results['img'] = np.concatenate([img, d8], axis=2)
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}(depth_token={self.depth_token!r}, '
                f'percentiles={self.percentiles})')


@MODELS.register_module()
class DetDataPreprocessor4(DetDataPreprocessor):
    """支持任意通道数的预处理：父类只做 pad / cast，归一化在这里做。"""
    def __init__(self, mean=None, std=None, **kwargs):
        super().__init__(mean=None, std=None, **kwargs)   # 绕过 3 通道断言
        self._use_norm = mean is not None and std is not None
        if self._use_norm:
            assert len(mean) == len(std)
            self.register_buffer(
                'mean4', torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1),
                persistent=False)
            self.register_buffer(
                'std4', torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1),
                persistent=False)

    def forward(self, data, training=False):
        data = super().forward(data, training)
        if self._use_norm:
            data['inputs'] = (data['inputs'] - self.mean4) / self.std4
        return data
