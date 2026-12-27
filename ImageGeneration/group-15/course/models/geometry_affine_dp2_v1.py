"""Frozen expression/pose/geometry E and conservative official-G fine tuning.

This module never loads an old fine-tuned checkpoint. Original G is loaded by
load_official_generator(); callers own cache/checkpoint provenance and duty limits.
After updates, baseline() is the CURRENT base without delta-W. For a true official
comparison, retain a separate frozen official G and use identical W/context/mask.
"""
from collections.abc import Mapping
from pathlib import Path
import math

import torch
from torch import nn

from .attribute_cosine_dp2_v1 import FullAttributesV1, _cache_tensor
from .conditional_dp2 import load_official_generator

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_NAMES = ("mouth_13_14_over_61_291", "eye_33_133", "eye_362_263")
# MediaPipe topology: 33/133 = subject-right, normally image-left; 362/263 =
# subject-left, normally image-right. Mirrored display reverses image-side names.
# Use index-based keys to avoid ambiguity in mirrored photographs.
GEOMETRY_POINT_GROUPS = ((13, 14, 61, 291),
                         (33, 133, 159, 145, 158, 153),
                         (362, 263, 386, 374, 385, 380))


def landmark_geometry(landmarks_xy, eps=1e-6):
    """Differentiable roll-insensitive ratios from normalized square-image XY.

    Accept [B,N,2], N>=387, floating point. Return geometry[B,3] in the fixed
    GEOMETRY_NAMES order plus numerical validity and diagnostics. Mouth uses
    p13-p14 over p61-p291. Each eye averages two vertical Euclidean distances
    and divides by the corner distance. Translation, uniform scale, and in-plane
    rotation leave nondegenerate ratios unchanged (up to numerical precision).

    Invalid/nonfinite selected coordinates or tiny denominators set valid=False
    and the corresponding ratio to zero. Callers MUST gate invalid observations;
    zero is a numerical sentinel, not a claimed closed mouth/eye. points_in_frame
    reports coordinate bounds only: neither it nor valid indicates visibility or
    occlusion, and the underlying wrapper supplies no per-point visibility.
    """
    if not isinstance(landmarks_xy, torch.Tensor):
        raise TypeError("landmarks_xy must be a torch.Tensor")
    if landmarks_xy.ndim != 3 or landmarks_xy.shape[-1] != 2 or landmarks_xy.shape[1] < 387:
        raise ValueError("Expected landmarks_xy with shape [B,N>=387,2]")
    if not landmarks_xy.is_floating_point():
        raise TypeError("Landmark coordinates must be floating point")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    xy = torch.nan_to_num(landmarks_xy, nan=0.0, posinf=0.0, neginf=0.0)
    distance = lambda a, b: torch.linalg.vector_norm(xy[:, a] - xy[:, b], dim=-1)
    numerators = torch.stack((
        distance(13, 14),
        0.5 * (distance(159, 145) + distance(158, 153)),
        0.5 * (distance(386, 374) + distance(385, 380)),
    ), dim=1)
    denominators = torch.stack((distance(61, 291), distance(33, 133), distance(362, 263)), dim=1)
    finite_points = torch.stack([
        torch.isfinite(landmarks_xy[:, group, :]).all(dim=-1).all(dim=-1)
        for group in GEOMETRY_POINT_GROUPS
    ], dim=1)
    points_in_frame = torch.stack([
        ((landmarks_xy[:, group, :] >= 0) & (landmarks_xy[:, group, :] <= 1)).all(dim=-1).all(dim=-1)
        for group in GEOMETRY_POINT_GROUPS
    ], dim=1) & finite_points
    finite_lengths = torch.isfinite(numerators) & torch.isfinite(denominators)
    valid = finite_points & finite_lengths & (denominators > eps)
    ratios = numerators / denominators.clamp_min(eps)
    geometry = torch.where(valid, ratios, torch.zeros_like(ratios))
    return {
        "geometry": geometry,
        "valid": valid,
        "all_valid": valid.all(dim=1),
        "numerators": numerators,
        "denominators": denominators,
        "finite_points": finite_points,
        "points_in_frame": points_in_frame,
    }


class FullGeometryAttributesV1(FullAttributesV1):
    """Frozen pretrained expression51 + rotation9 + mouth/eye geometry3.

    Inherits the existing frozen pretrained MediaPipe and DECA weights and fixed
    ROI semantics. No no_grad/detach is applied: image-input gradients survive.
    The legacy aperture field remains p13-p14 / p78-p308, while geometry[:,0]
    deliberately uses the requested outer-mouth denominator p61-p291.
    """
    feature_dim = 63
    geometry_names = GEOMETRY_NAMES

    def forward(self, rgb, roi):
        measured = super().forward(rgb, roi)
        geometry = landmark_geometry(measured["landmarks_xy"])
        measured["geometry"] = geometry["geometry"]
        measured["condition"] = torch.cat((measured["condition"], geometry["geometry"]), dim=1)
        measured["geometry_valid"] = geometry["valid"]
        measured["geometry_diagnostics"] = {k: v for k, v in geometry.items() if k != "geometry"}
        return measured


class GeometryAffineDP2V1(nn.Module):
    """Official G plus a zero-start geometry branch and coarse style affines.

    cache contains feature_mean[63], feature_scale[63], style_scale[512],
    candidate_w[K,512], candidate_condition[K,63], and candidate_bank[K].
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
            "feature_mean": _cache_tensor(cache, "feature_mean", (63,)),
            "feature_scale": _cache_tensor(cache, "feature_scale", (63,)),
            "style_scale": _cache_tensor(cache, "style_scale", (512,)),
            "candidate_w": _cache_tensor(cache, "candidate_w", (None, 512)),
            "candidate_condition": _cache_tensor(cache, "candidate_condition", (None, 63)),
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
            nn.Linear(638, 128), nn.SiLU(),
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
        """Open only original coarse-stage style affines and the small branch.

        Each affine/affine_beta includes its own weight and bias. Convolution
        kernels and convolution biases remain frozen, including in these blocks.
        The six original decoder blocks produce 16,32,64,128,256,256 pixels;
        only style modulation in the first three blocks can change here.
        """
        self.requires_grad_(False)
        self.base.eval()
        self.condition_net.requires_grad_(True)
        self.condition_head.requires_grad_(True)
        if len(self.base.decoder) != 6:
            raise ValueError("Unexpected official FDF decoder: expected six blocks")
        allowed = {f"condition_net.{n}" for n, _ in self.condition_net.named_parameters()}
        allowed.update(f"condition_head.{n}" for n, _ in self.condition_head.named_parameters())
        module_names = []
        for i in range(3):
            block = self.base.decoder[i]
            for conv_name in ("conv0", "conv1"):
                conv = getattr(block, conv_name)
                for affine_name in ("affine", "affine_beta"):
                    affine = getattr(conv, affine_name, None)
                    if not isinstance(affine, nn.Module):
                        raise ValueError(f"Missing official affine: decoder.{i}.{conv_name}.{affine_name}")
                    prefix = f"base.decoder.{i}.{conv_name}.{affine_name}"
                    module_names.append(prefix)
                    affine.requires_grad_(True)
                    allowed.update(f"{prefix}.{n}" for n, _ in affine.named_parameters())
        trainable = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        actual = {n for n, _ in trainable}
        if actual != allowed:
            raise RuntimeError(f"Trainable whitelist mismatch: {sorted(actual ^ allowed)}")
        self.trainable_module_names = tuple(module_names) + ("condition_net", "condition_head")
        return trainable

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
        if features.shape != (index.numel(), 63):
            raise ValueError("Features must have shape (number_of_indices, 63)")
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
