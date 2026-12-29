# -*- coding: utf-8 -*-
"""双分支 Swin-T 的 RGB-D backbone，按 DA-Fusion (arXiv 2607.17754) 实现融合。

论文定义（III.C / III.D）
------------------------
DS = Deformable Self-Attention（可变形**自**注意力）
     query/key/value 都来自同一个模态，reference points 取均匀网格，
     offset 由 query 经 offset 网络预测，在自身特征图上双线性采样后做注意力。
     作用：模态内特征精修 —— f_rgb -> f'_rgb，f_d -> f'_d

DC = Deformable Cross-Attention（可变形**交叉**注意力）
     RGB 的 query 预测 offset 去采样深度的 K/V；深度的 query 去采样 RGB 的 K/V。
     两个方向的输出 concat 起来作为该层的融合特征 f_i。

每个 stage 的顺序：  f_rgb/f_d --DS--> f'_rgb/f'_d --DC--> f_i

融合模式 fusion
---------------
    'gate'         : 门控融合（最省，非论文方案）
    'hybrid'       : stage1/2 门控，stage3/4 DS（消融用）
    'ds_all'       : 每层只做 DS（对应论文 "Ours (DS)" 的减配版）
    'dsdc_all'     : 每层 DS + DC（论文完整方案）
    'dsdc_hybrid'  : stage1/2 门控，stage3/4 DS+DC（显存友好）

放置
    cp depth/rgbd_swin_fusion.py <mmdet>/mmdet/models/backbones/
    echo "from .rgbd_swin_fusion import RGBDSwinFusion" >> \
         <mmdet>/mmdet/models/backbones/__init__.py
"""
import copy
import inspect

import torch
import torch.nn as nn
from mmengine.model import BaseModule

from mmdet.models.backbones import SwinTransformer
from mmdet.registry import MODELS

try:
    from mmcv.ops import MultiScaleDeformableAttention as _MSDA
    _HAS_MSDA = True
    _MSDA_BATCH_FIRST = 'batch_first' in inspect.signature(_MSDA.__init__).parameters
except Exception:                                    # mmcv 未编译该算子
    _MSDA = None
    _HAS_MSDA = False
    _MSDA_BATCH_FIRST = False


# --------------------------------------------------------------------------- #
# 基础模块
# --------------------------------------------------------------------------- #
class DeformAttn(nn.Module):
    """单层可变形注意力：query 来自 q_feat，key/value 来自 kv_feat。

    - q_feat 与 kv_feat 相同时 = 可变形自注意力（DS）
    - 不同时 = 可变形交叉注意力（DC）
    """

    def __init__(self, c, num_heads=8, num_points=4, residual=True):
        super().__init__()
        if not _HAS_MSDA:
            raise RuntimeError(
                'mmcv.ops.MultiScaleDeformableAttention 不可用；'
                '请改用 fusion="gate"，或检查 mmcv 编译。')
        assert c % num_heads == 0, f'通道 {c} 不能被 num_heads={num_heads} 整除'
        kwargs = dict(embed_dims=c, num_heads=num_heads,
                      num_levels=1, num_points=num_points)
        if _MSDA_BATCH_FIRST:
            kwargs['batch_first'] = True
        self.attn = _MSDA(**kwargs)
        self.batch_first = _MSDA_BATCH_FIRST
        self.residual = residual

    @staticmethod
    def _ref_points(b, h, w, device, dtype):
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        ref = torch.stack([xx, yy], dim=-1).reshape(1, h * w, 1, 2)
        return ref.expand(b, -1, -1, -1).contiguous()

    def forward(self, q_feat, kv_feat):
        b, c, h, w = q_feat.shape
        if self.batch_first:
            q = q_feat.flatten(2).transpose(1, 2).contiguous()     # B, L, C
            v = kv_feat.flatten(2).transpose(1, 2).contiguous()
        else:
            q = q_feat.flatten(2).permute(2, 0, 1).contiguous()    # L, B, C
            v = kv_feat.flatten(2).permute(2, 0, 1).contiguous()

        ref = self._ref_points(b, h, w, q_feat.device, q_feat.dtype)
        shapes = torch.as_tensor([[h, w]], dtype=torch.long, device=q_feat.device)
        start = torch.as_tensor([0], dtype=torch.long, device=q_feat.device)

        out = self.attn(query=q, value=v, reference_points=ref,
                        spatial_shapes=shapes, level_start_index=start)

        if self.batch_first:
            out = out.transpose(1, 2).reshape(b, c, h, w)
        else:
            out = out.permute(1, 2, 0).reshape(b, c, h, w)
        return q_feat + out if self.residual else out


class GateFusion(nn.Module):
    """同位置门控融合（通道 + 空间），两个分支通道数相同。"""

    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(c * 2, c, kernel_size=1, bias=True),
            nn.Sigmoid())

    def forward(self, fr, fd):
        return fr + self.gate(torch.cat([fr, fd], dim=1)) * fd


class DSFusion(nn.Module):
    """只做 DS：两个模态各自做可变形自注意力，再相加。"""

    def __init__(self, c, num_heads=8, num_points=4):
        super().__init__()
        self.ds_rgb = DeformAttn(c, num_heads, num_points)
        self.ds_d = DeformAttn(c, num_heads, num_points)

    def forward(self, fr, fd):
        return self.ds_rgb(fr, fr) + self.ds_d(fd, fd)


class DSDCFusion(nn.Module):
    """论文完整模块：DS（模态内精修）+ DC（双向可变形交叉注意力）。

        f'_rgb = DS_rgb(f_rgb)
        f'_d   = DS_d(f_d)
        z_rgb  = DC(query=f'_rgb, value=f'_d)      # RGB 查询深度
        z_d    = DC(query=f'_d,   value=f'_rgb)    # 深度查询 RGB
        f_i    = proj(concat(z_rgb, z_d))
    """

    def __init__(self, c, num_heads=8, num_points=4, use_ds=True):
        super().__init__()
        self.use_ds = use_ds
        if use_ds:
            self.ds_rgb = DeformAttn(c, num_heads, num_points)
            self.ds_d = DeformAttn(c, num_heads, num_points)
        self.dc_rgb2d = DeformAttn(c, num_heads, num_points, residual=False)
        self.dc_d2rgb = DeformAttn(c, num_heads, num_points, residual=False)
        self.proj = nn.Conv2d(c * 2, c, kernel_size=1)
        self.norm = nn.BatchNorm2d(c)

    def forward(self, fr, fd):
        if self.use_ds:
            fr = self.ds_rgb(fr, fr)
            fd = self.ds_d(fd, fd)
        z_rgb = self.dc_rgb2d(fr, fd)      # RGB 作 query，采样深度
        z_d = self.dc_d2rgb(fd, fr)        # 深度作 query，采样 RGB
        fused = self.proj(torch.cat([z_rgb, z_d], dim=1))
        return fr + torch.relu(self.norm(fused))


# --------------------------------------------------------------------------- #
# Backbone
# --------------------------------------------------------------------------- #
@MODELS.register_module()
class RGBDSwinFusion(BaseModule):
    """RGB + 深度双分支 Swin，输出融合后的四层特征给 FPN。"""

    def __init__(self,
                 embed_dims=96,
                 depths=(2, 2, 6, 2),
                 num_heads=(3, 6, 12, 24),
                 window_size=7,
                 out_indices=(0, 1, 2, 3),
                 patch_size=4,
                 pretrain_img_size=224,
                 drop_path_rate=0.2,
                 fusion='dsdc_all',
                 ds_heads=8,
                 ds_points=4,
                 depth_in_channels=1,          # 1=单通道深度复制成3通道；3=HHA 三通道
                 in_channels=4,
                 init_cfg=None,
                 **kwargs):                     # 吞掉 ResNet 专用参数
        super().__init__(init_cfg=None)
        assert len(out_indices) == len(depths)

        # 只接受显式的 .pth 权重；父配置递归合并进来的
        # torchvision://resnet50 之类的 init_cfg 一律忽略。
        if isinstance(init_cfg, dict) and not str(
                init_cfg.get('checkpoint', '')).endswith('.pth'):
            init_cfg = None

        swin_cfg = dict(
            pretrain_img_size=pretrain_img_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dims=embed_dims,
            depths=list(depths),
            num_heads=list(num_heads),
            window_size=window_size,
            out_indices=tuple(out_indices),
            drop_path_rate=drop_path_rate,
        )
        self.rgb = SwinTransformer(init_cfg=copy.deepcopy(init_cfg), **swin_cfg)
        self.dpt = SwinTransformer(init_cfg=copy.deepcopy(init_cfg), **swin_cfg)

        channels = [embed_dims * 2 ** i for i in range(len(depths))]
        if fusion == 'gate':
            modes = ['gate'] * len(channels)
        elif fusion == 'hybrid':
            modes = ['gate', 'gate', 'ds', 'ds'][:len(channels)]
        elif fusion == 'ds_all':
            modes = ['ds'] * len(channels)
        elif fusion == 'dsdc_all':
            modes = ['dsdc'] * len(channels)
        elif fusion == 'dsdc_hybrid':
            modes = ['gate', 'gate', 'dsdc', 'dsdc'][:len(channels)]
        else:
            raise ValueError(f'未知 fusion 模式: {fusion}')

        builders = {
            'gate': lambda c: GateFusion(c),
            'ds': lambda c: DSFusion(c, ds_heads, ds_points),
            'dsdc': lambda c: DSDCFusion(c, ds_heads, ds_points),
        }
        self.fuse = nn.ModuleList([builders[m](c) for c, m in zip(channels, modes)])
        self.fusion = fusion
        self.fusion_modes = tuple(modes)
        self.depth_in_channels = depth_in_channels
        self.out_channels = tuple(channels)

    def forward(self, x):
        rgb = x[:, :3]
        if self.depth_in_channels == 3:
            d3 = x[:, 3:6]                       # HHA 三通道
        else:
            d3 = x[:, 3:4].repeat(1, 3, 1, 1)    # 单通道深度复制成 3 通道
        fr = self.rgb(rgb)
        fd = self.dpt(d3)
        return tuple(self.fuse[i](fr[i], fd[i]) for i in range(len(fr)))
