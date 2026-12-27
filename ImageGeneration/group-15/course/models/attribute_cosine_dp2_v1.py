"""Complete frozen attributes and a bounded condition interface for official DP2.

The default baseline() is only an official reference before any base update.
Keep a separate frozen official generator for all post-training comparisons.
"""
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from .conditional_dp2 import load_official_generator
from .frozen_expression_torch_v1 import FrozenExpressionTorchV1
from .nonidentity_deca import DECAExpressionPose, axis_angle_to_matrix

ROOT = Path(__file__).resolve().parents[2]


class FullAttributesV1(nn.Module):
    """Frozen expression51 and global head pose, with input autograd intact.

    rgb: float32 RGB[0,1], (1,3,256,256).
    roi: unexpanded official FACE_RECTS in normalized image coordinates;
    rotation is in radians. The MediaPipe wrapper applies its own 1.5 expansion.
    DECA sees the full, unrotated RGB256 image, never the MP-aligned crop.
    """

    feature_dim = 60
    expression_dim = 51

    def __init__(self):
        super().__init__()
        self.mp = FrozenExpressionTorchV1(padding="border", sampling_offset=0.5)
        self.deca = DECAExpressionPose()
        keep = [i for i, name in enumerate(self.mp.names) if name != "_neutral"]
        if len(self.mp.names) != 52 or len(keep) != 51:
            raise ValueError("Unexpected pinned MediaPipe attribute schema")
        self.expression_names = [self.mp.names[i] for i in keep]
        self.register_buffer("expression_indices", torch.tensor(keep, dtype=torch.long))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Frozen BatchNorm state is part of E, not just its learned parameters.
        super().train(False)
        return self

    def forward(self, rgb, roi):
        if rgb.shape != (1, 3, 256, 256) or rgb.dtype != torch.float32:
            raise ValueError("FullAttributesV1 requires float32 RGB[0,1] batch1 256")
        measured = self.mp(rgb, roi)
        expression = measured["blendshapes"].index_select(1, self.expression_indices)
        head = self.deca(rgb)[:, 50:53]
        condition = torch.cat((expression, axis_angle_to_matrix(head).flatten(1)), dim=1)
        return {
            "expression": expression,
            "head": head,
            "condition": condition,
            "landmarks_xy": measured["landmarks_xy"],
            "presence_logit": measured["presence_logit"],
            "aperture": measured["mouth_aperture"],
        }


def _cache_tensor(cache, name, shape, integer=False):
    value = torch.as_tensor(cache[name]).detach().cpu().clone()
    if integer:
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"{name} must contain integer indices")
        value = value.long()
    else:
        value = value.float()
    if value.ndim != len(shape) or any(s is not None and value.shape[i] != s for i, s in enumerate(shape)):
        raise ValueError(f"Unexpected {name} shape: {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"Non-finite cache tensor: {name}")
    return value


class AttributeCosineDP2V1(nn.Module):
    """Official G plus a zero-start condition branch; no old routing MLP.

    cache contains feature_mean[60], feature_scale[60], style_scale[512],
    candidate_w[K,512], candidate_condition[K,60], and candidate_bank[K].
    Candidate W must already have been reproduced from the recorded official z.
    The caller records cache/checkpoint provenance and enforces GPU duty limits.
    """

    def __init__(self, cache, device="cuda"):
        super().__init__()
        if not isinstance(cache, Mapping):
            cache_path = Path(cache)
            if not cache_path.is_absolute():
                cache_path = ROOT / cache_path
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(cache, Mapping):
            raise TypeError("cache must be a tensor mapping or a trusted tensor-cache path")
        values = {
            "feature_mean": _cache_tensor(cache, "feature_mean", (60,)),
            "feature_scale": _cache_tensor(cache, "feature_scale", (60,)),
            "style_scale": _cache_tensor(cache, "style_scale", (512,)),
            "candidate_w": _cache_tensor(cache, "candidate_w", (None, 512)),
            "candidate_condition": _cache_tensor(cache, "candidate_condition", (None, 60)),
            "candidate_bank": _cache_tensor(cache, "candidate_bank", (None,), integer=True),
        }
        count = values["candidate_w"].shape[0]
        if count < 1 or values["candidate_condition"].shape[0] != count or values["candidate_bank"].shape[0] != count:
            raise ValueError("Candidate cache lengths differ or are empty")
        if not bool((values["feature_scale"] > 0).all()) or not bool((values["style_scale"] > 0).all()):
            raise ValueError("Feature and style scales must be strictly positive")

        bank = torch.load(ROOT / "data/course/context_bank.pt", map_location="cpu", weights_only=True)
        values["bank_context"] = _cache_tensor(bank, "context", (None, 3, 256, 256))
        values["bank_mask"] = _cache_tensor(bank, "mask", (None, 1, 256, 256))
        if values["bank_context"].shape[0] != values["bank_mask"].shape[0]:
            raise ValueError("Context and mask bank lengths differ")
        if not bool(((values["candidate_bank"] >= 0) & (values["candidate_bank"] < values["bank_context"].shape[0])).all()):
            raise ValueError("Candidate bank index is outside the existing context bank")

        self.base = load_official_generator(device).eval().requires_grad_(False)
        for name, value in values.items():
            self.register_buffer(name, value)
        self.condition_net = nn.Sequential(
            nn.Linear(632, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
        )
        self.condition_head = nn.Linear(128, 512, bias=False)
        nn.init.zeros_(self.condition_head.weight)
        self.to(device)
        self.configure_training()

    def train(self, mode=True):
        super().train(mode)
        # Original G uses a fixed inference prior and update_emas=False.
        self.base.eval()
        return self

    def configure_training(self):
        self.requires_grad_(False)
        self.condition_net.requires_grad_(True)
        self.condition_head.requires_grad_(True)
        for block in self.base.decoder[3:]:
            block.conv0.requires_grad_(True)
            block.conv1.requires_grad_(True)
        # Encoder, mapping, unet skips, early decoder blocks and to_rgb stay frozen.
        return [(name, parameter) for name, parameter in self.named_parameters() if parameter.requires_grad]

    def _indices(self, index):
        index = torch.as_tensor(index, device=self.candidate_w.device)
        if index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError("Candidate indices must be integers")
        if index.ndim == 0:
            index = index[None]
        if index.ndim != 1:
            raise ValueError("Candidate indices must be a vector")
        return index.long()

    def normalized_delta(self, features, index):
        index = self._indices(index)
        if features.shape != (index.numel(), 60):
            raise ValueError("Features must have shape (number_of_indices, 60)")
        if features.device != self.candidate_w.device or features.dtype != self.candidate_w.dtype:
            raise ValueError("Features must share the candidate W device and float32 dtype")
        canonical = self.candidate_condition[index]
        source = (features - self.feature_mean) / self.feature_scale
        origin = (canonical - self.feature_mean) / self.feature_scale
        difference = (features - canonical) / self.feature_scale
        normalized_w = (self.candidate_w[index] - self.base.style_net.w_avg) / self.style_scale
        value = self.condition_net(torch.cat((source, difference, normalized_w), dim=1))
        anchor = self.condition_net(torch.cat((origin, torch.zeros_like(difference), normalized_w), dim=1))
        raw = self.condition_head(value - anchor)
        return 0.35 * torch.tanh(raw / 0.35)

    def delta_w(self, features, index):
        return self.normalized_delta(features, index) * self.style_scale

    def render(self, features, index, adapt=True):
        index = self._indices(index)
        w = self.candidate_w[index]
        if adapt:
            w = w + self.delta_w(features, index)
        bank = self.candidate_bank[index]
        return self.base(
            condition=self.bank_context[bank],
            mask=self.bank_mask[bank],
            w=w,
            update_emas=False,
        )["img"]

    def baseline(self, index):
        """Current base without condition adaptation; official only at zero step."""
        index = self._indices(index)
        return self.render(self.candidate_condition[index], index, adapt=False)

    def forward(self, features, index, adapt=True):
        return self.render(features, index, adapt=adapt)
