"""Condition the existing DP2 G through zero-initialized decoder adapters."""
import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def load_official_generator(device="cuda"):
    os.environ.setdefault("TORCH_HOME", str(ROOT / "weights/torch"))
    sys.path.insert(0, str(ROOT / "third_party/deep_privacy2"))
    from dp2.utils import load_config
    from dp2.infer import build_trained_generator
    previous = Path.cwd()
    try:
        os.chdir(ROOT / "third_party/deep_privacy2")
        configuration = load_config("configs/fdf/stylegan.py")
        model = build_trained_generator(configuration, map_location=device)
    finally:
        os.chdir(previous)
    return model


class ConditionalDP2(nn.Module):
    def __init__(self, base, feature_dim=56, hidden=256, strength=.25):
        super().__init__()
        self.base = base
        self.strength = strength
        self.conditioner = nn.Sequential(nn.Linear(feature_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.projections = nn.ModuleList([nn.Linear(hidden, 2 * block.out_channels) for block in base.decoder])
        for projection in self.projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_std", torch.ones(feature_dim))
        self.register_buffer("fixed_context", torch.zeros(1, 3, 256, 256))
        self.register_buffer("fixed_mask", torch.zeros(1, 1, 256, 256))

    def forward(self, features, z=None, w=None, context=None, mask=None, use_condition=True, truncation=.7):
        count = features.shape[0]
        # Normal course inference supplies only E features and independent identity noise.
        # context/mask are exposed solely for the original-mode equivalence audit.
        if context is None or mask is None:
            raise ValueError("A verified source-independent ContextBank input is required; the all-zero prior was experimentally invalid")
        if w is None:
            if z is None:
                z = torch.randn(count, self.base.z_channels, device=features.device)
            raw = self.base.style_net(z, update_emas=False)
            w = self.base.style_net.w_avg.to(raw.dtype).lerp(raw, truncation)
        handles = []
        if use_condition:
            hidden = self.conditioner((features-self.feature_mean)/self.feature_std.clamp_min(.05))
            for block, projection in zip(self.base.decoder, self.projections):
                scale, shift = projection(hidden).chunk(2, dim=-1)
                scale = self.strength * scale.tanh()[:, :, None, None]
                shift = self.strength * shift.tanh()[:, :, None, None]
                def modulate(module, arguments, output, scale=scale, shift=shift):
                    return output * (1 + scale) + shift
                handles.append(block.register_forward_hook(modulate))
        try:
            return self.base(condition=context, mask=mask, w=w, update_emas=False)["img"]
        finally:
            for handle in handles:
                handle.remove()
