"""Restorable memory adaptation; imports never start a GPU task.
No upstream files, parameter values, precision, or sampler equations are changed.
The caller must measure CUDA peak memory; an 8 GiB peak is NOT guaranteed.
"""
import functools
import torch
from torch.utils.checkpoint import checkpoint


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for entry in value.values():
            yield from _tensors(entry)
    elif isinstance(value, (tuple, list)):
        for entry in value:
            yield from _tensors(entry)


class CheckpointHandle:
    def __init__(self):
        self._patches = []
        self.entries = []
        self.restored = False

    def add(self, module, label):
        if self.restored:
            raise RuntimeError("Cannot extend a restored handle")
        if getattr(module, "_official_ab_checkpoint_wrapped", False):
            raise RuntimeError(f"Already checkpoint-wrapped: {label}")
        if module.training or any(p.requires_grad for p in module.parameters()):
            raise RuntimeError(f"Expected frozen eval module: {label}")
        original = module.forward
        had_instance = "forward" in module.__dict__
        old_instance = module.__dict__.get("forward")
        entry = {
            "module": label,
            "class": type(module).__module__ + "." + type(module).__name__,
            "checkpointed_calls": 0, "ordinary_calls": 0,
        }

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            need_grad = torch.is_grad_enabled() and any(
                t.requires_grad for t in _tensors((args, kwargs)))
            if not need_grad:
                entry["ordinary_calls"] += 1
                return original(*args, **kwargs)
            if module.training:
                raise RuntimeError(f"Module left eval mode: {label}")
            entry["checkpointed_calls"] += 1
            return checkpoint(original, *args, use_reentrant=False,
                              preserve_rng_state=True, **kwargs)

        module.forward = wrapped
        module._official_ab_checkpoint_wrapped = True
        self._patches.append((module, had_instance, old_instance, wrapped))
        self.entries.append(entry)

    def report(self):
        return {
            "method": "torch checkpoint(use_reentrant=False)",
            "preserve_rng_state": True,
            "changes_precision_or_math": False,
            "gpu_peak_below_8gib_verified_here": False,
            "restored": self.restored,
            "modules": [dict(entry) for entry in self.entries],
        }

    def restore(self):
        if self.restored:
            return
        for module, had_instance, old_instance, wrapped in reversed(self._patches):
            if module.forward is not wrapped:
                raise RuntimeError("Forward changed after checkpoint installation")
            if had_instance:
                module.forward = old_instance
            else:
                del module.forward
            del module._official_ab_checkpoint_wrapped
        self.restored = True


def install_decoder_checkpointing(model, *, attribute_loss=None,
                                 checkpoint_farl=False):
    """Call after freezing/eval. Ordinary no-grad decode keeps its original path.
    Keep the handle alive until autograd is finished. Optional FaRL wrapping
    targets each residual transformer block, without changing FaRL features.
    """
    decoder = model.first_stage_model.decoder
    if decoder.training or any(p.requires_grad for p in decoder.parameters()):
        raise RuntimeError("VAE decoder must be frozen and in eval mode")
    classes = {"ResnetBlock", "AttnBlock", "MemoryEfficientAttnBlock",
               "LinAttnBlock", "Upsample"}
    selected = [(f"first_stage_model.decoder.{name}", module)
                for name, module in decoder.named_modules()
                if name and type(module).__name__ in classes]
    if not selected:
        raise RuntimeError("No recognized official VAE decoder blocks")
    if checkpoint_farl:
        if attribute_loss is None:
            raise ValueError("attribute_loss required for FaRL checkpointing")
        if attribute_loss.training or any(
                p.requires_grad for p in attribute_loss.parameters()):
            raise RuntimeError("FaRL must be frozen and in eval mode")
        blocks = attribute_loss.feat_ext_model.transformer.resblocks
        if not len(blocks):
            raise RuntimeError("No FaRL residual blocks")
        selected.extend(
            (f"attribute_loss.feat_ext_model.transformer.resblocks.{i}", block)
            for i, block in enumerate(blocks))
    handle = CheckpointHandle()
    try:
        for label, module in selected:
            handle.add(module, label)
    except Exception:
        handle.restore()
        raise
    return handle


def offload_text_encoder_after_conditioning(model, conditions):
    """Call after both cond/uncond exist; caller caches them for all samples.
    Existing CUDA condition tensors stay unchanged. The encoder must be moved
    back before calling encode again. Does not purge cache or synchronize.
    """
    encoder = model.cond_stage_model
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Text encoder must be frozen and in eval mode")
    tensors = list(_tensors(conditions))
    if not tensors or not any(t.device.type == "cuda" for t in tensors):
        raise ValueError("Supply already generated CUDA conditioning tensors")
    if any(t.requires_grad for t in tensors):
        raise ValueError("Official inference conditions must be frozen")
    before = [(id(t), t.data_ptr(), str(t.device), str(t.dtype)) for t in tensors]
    params = list(encoder.parameters())
    devices = sorted({str(p.device) for p in params})
    moved = sum(p.numel() * p.element_size() for p in params
                if p.device.type == "cuda")
    encoder.to(device="cpu")
    after = [(id(t), t.data_ptr(), str(t.device), str(t.dtype)) for t in tensors]
    if before != after:
        raise RuntimeError("Condition tensors changed during offload")
    return {
        "component": "cond_stage_model", "previous_devices": devices,
        "current_devices": sorted({str(p.device) for p in encoder.parameters()}),
        "cuda_parameter_bytes_offloaded": moved,
        "condition_tensors_unchanged": True, "condition_tensors": len(tensors),
        "warning": "Restore encoder device before calling encode again.",
    }
