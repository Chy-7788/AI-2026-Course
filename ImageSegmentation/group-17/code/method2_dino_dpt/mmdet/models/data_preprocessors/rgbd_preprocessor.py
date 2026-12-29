# Copyright (c) OpenMMLab. All rights reserved.
"""4-channel (RGB + depth) data preprocessor with a correct BGR -> RGB swap.

``DetDataPreprocessor`` implements ``bgr_to_rgb`` as ``inputs[:, [2, 1, 0]]``
which silently drops the depth channel.  This subclass disables the parent
swap, keeps all four channels, and normalises them with per-channel statistics
(three RGB channels + one depth channel).
"""
import torch
from mmdet.models.data_preprocessors.data_preprocessor import \
    DetDataPreprocessor
from mmdet.registry import MODELS

__all__ = ['RGBDPreprocessor']


@MODELS.register_module()
class RGBDPreprocessor(DetDataPreprocessor):
    """Data preprocessor for 4-channel RGB-D input.

    Args:
        mean (Sequence[float]): Per-channel means in RGB order + depth,
            e.g. ``(123.675, 116.28, 103.53, 127.5)``.
        std (Sequence[float]): Per-channel stds.
        bgr_to_rgb (bool): Swap the first three channels from BGR to RGB.
            Defaults to True (the depth channel is kept in place).
    """

    def __init__(self,
                 mean=(123.675, 116.28, 103.53, 127.5),
                 std=(58.395, 57.12, 57.375, 63.75),
                 bgr_to_rgb: bool = True,
                 **kwargs) -> None:
        super().__init__(mean=None, std=None, bgr_to_rgb=False, **kwargs)
        self._swap_bgr = bgr_to_rgb
        assert len(mean) == len(std)
        self.register_buffer(
            'mean4',
            torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1),
            persistent=False)
        self.register_buffer(
            'std4',
            torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1),
            persistent=False)

    def forward(self, data, training: bool = False):
        data = super().forward(data, training)
        x = data['inputs']
        if self._swap_bgr and x.shape[1] == 4:
            x = x[:, [2, 1, 0, 3]]
        data['inputs'] = (x - self.mean4) / self.std4
        return data
