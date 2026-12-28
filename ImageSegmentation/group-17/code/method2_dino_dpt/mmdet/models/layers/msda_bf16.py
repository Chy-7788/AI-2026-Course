# Copyright (c) OpenMMLab. All rights reserved.
"""Make mmcv's multi-scale deformable attention bfloat16-safe.

``ms_deform_attn_forward_cuda`` only implements float32 / float16.  Under a
bfloat16 autocast context the op therefore raises
``RuntimeError: "ms_deform_attn_forward_cuda" not implemented for 'BFloat16'``.

``apply_msda_bf16_patch`` wraps the op so that bfloat16 inputs are cast to
float32, computed, and cast back.  This keeps the rest of the network in
bfloat16 (which is much more stable than float16 for ViT training) while only
this small op pays the float32 cost.
"""
import torch
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention

_ORIGINAL_FORWARD = MultiScaleDeformableAttention.forward

# dtype used to run the CUDA kernel when the inputs arrive in bfloat16.
# float32 is the safe default; float16 is faster (the kernel supports it) but
# has a smaller exponent range.  Set through ``set_msda_compute_dtype``.
_COMPUTE_DTYPE = torch.float32


def set_msda_compute_dtype(dtype) -> None:
    """Choose float32 (safe) or float16 (faster) for the msda kernel."""
    global _COMPUTE_DTYPE
    assert dtype in (torch.float32, torch.float16)
    _COMPUTE_DTYPE = dtype


def _cast(t):
    if (torch.is_tensor(t) and t.is_floating_point()
            and t.dtype == torch.bfloat16):
        return t.to(_COMPUTE_DTYPE)
    return t


def _bf16_safe_forward(self, *args, **kwargs):
    has_bf16 = any(
        torch.is_tensor(a) and a.dtype == torch.bfloat16
        for a in list(args) + list(kwargs.values()))
    # Always run the op with autocast disabled: even when the *inputs* are
    # float32, the internal projections (sampling_offsets / attention_weights)
    # would otherwise be computed in bfloat16 by the ambient autocast and the
    # CUDA kernel only implements float32 / float16.
    with torch.autocast(device_type='cuda', enabled=False):
        out = _ORIGINAL_FORWARD(
            self,
            *[_cast(a) for a in args],
            **{k: _cast(v) for k, v in kwargs.items()})
    return out.to(torch.bfloat16) if (has_bf16 and torch.is_tensor(out)) else out


def apply_msda_bf16_patch():
    """Idempotent monkey patch."""
    if getattr(MultiScaleDeformableAttention, '_bf16_patched', False):
        return
    MultiScaleDeformableAttention.forward = _bf16_safe_forward
    MultiScaleDeformableAttention._bf16_patched = True


# ---------------------------------------------------------------------------
# sigmoid_focal_loss (used by DINOHead) has the same problem: no bf16 kernel.
# mmdet wraps mmcv's op as ``_sigmoid_focal_loss`` and calls it with
# positional args, so the wrapper must accept anything and cast tensors only.
# ---------------------------------------------------------------------------
def _focal_safe(orig):
    def wrapper(*args, **kwargs):
        has_bf16 = any(
            torch.is_tensor(a) and a.dtype == torch.bfloat16 for a in args) or any(
            torch.is_tensor(v) and v.dtype == torch.bfloat16
            for v in kwargs.values())
        if not has_bf16:
            return orig(*args, **kwargs)
        new_args = [
            a.float() if torch.is_tensor(a) and a.dtype == torch.bfloat16 else a
            for a in args
        ]
        new_kwargs = {
            k: (v.float() if torch.is_tensor(v) and v.dtype == torch.bfloat16
                else v)
            for k, v in kwargs.items()
        }
        return orig(*new_args, **new_kwargs).float()

    return wrapper


def apply_focal_bf16_patch():
    """Idempotent patch of mmcv's focal loss and mmdet's alias of it."""
    import mmcv.ops
    import mmdet.models.losses.focal_loss as _fl
    if getattr(mmcv.ops.sigmoid_focal_loss, '_bf16_patched', False):
        return
    patched = _focal_safe(mmcv.ops.sigmoid_focal_loss)
    patched._bf16_patched = True
    mmcv.ops.sigmoid_focal_loss = patched
    if hasattr(_fl, '_sigmoid_focal_loss'):
        _fl._sigmoid_focal_loss = patched
    if hasattr(_fl, 'sigmoid_focal_loss'):
        # keep the public wrapper consistent too
        pass
