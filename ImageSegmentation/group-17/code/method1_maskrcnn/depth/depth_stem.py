# -*- coding: utf-8 -*-
"""4 通道输入的 ResNet：让 stem(conv1 + bn1) 真正可训练。

背景：mmdet 的检测配置默认 frozen_stages=1，`_freeze_stages()` 会冻结
conv1/norm1 和 layer1；更关键的是 `ResNet.train()` 每次都会再次调用
`_freeze_stages()`，所以在 `__init__` 里手动解冻是无效的——一调 `.train()`
又冻回去，新增的深度通道（conv1 第 4 列）永远拿不到梯度、恒为 0。

因此这里重写 `_freeze_stages()`：先让父类照常冻结 layer1，再把 stem 解冻。

放置：复制到 <mmdet>/mmdet/models/backbones/，
并在 <mmdet>/mmdet/models/backbones/__init__.py 末尾加：
    from .depth_stem import ResNetDepthStem
"""
from mmdet.registry import MODELS

from .resnet import ResNet


@MODELS.register_module()
class ResNetDepthStem(ResNet):
    """ResNet，但 stem 保持可训练（用于 RGB-D 4 通道输入）。"""

    def _freeze_stages(self):
        super()._freeze_stages()          # layer1 及之后照常冻结
        for m in (self.conv1, self.norm1):
            for p in m.parameters():
                p.requires_grad = True    # stem 解冻
