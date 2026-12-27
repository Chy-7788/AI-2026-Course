"""Four explicit LP-motion map residuals for the unchanged SD2 inpaint G.

This module loads no model, motion cache, checkpoint or RGB teacher.  A caller
must supply detached FP32 maps with the separately audited crop/affine receipt.
It does not make the old E63 Runtime or its checkpoint format compatible.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


SITES = ((64, 2, 320), (32, 5, 640), (16, 8, 1280), (8, 11, 1280))
ADAPTER_PARAMETERS = 128288
LORA_PARAMETERS = 829952
JOINT_PARAMETERS = 958240
REGISTRATION_NAME = 'lp_spatial_condition006'


def need(value, message):
    if not value:
        raise ValueError(message)


def tensor_sha256(value):
    cpu = value.detach().cpu().contiguous()
    descriptor = str((str(cpu.dtype), tuple(cpu.shape))).encode('ascii')
    return hashlib.sha256(descriptor + cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


class ExactResidualAdd(torch.autograd.Function):
    """Keep native signed-zero bytes and send gradients to zero terminal heads."""

    @staticmethod
    def forward(ctx, native, residual):
        if int(residual.detach().count_nonzero()) == 0:
            return native.clone()
        return native + residual

    @staticmethod
    def backward(ctx, gradient):
        return gradient, gradient


class SpatialConditionAdapter(nn.Module):
    def __init__(self, *, seed=20261030):
        super().__init__()
        # Constructors consume only this private CPU RNG stream.  Master
        # parameters stay FP32 even when the native G feature tensors are half.
        with torch.random.fork_rng(devices=[]):
            private = torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(private.get_state())
            self.shared = nn.Conv2d(42, 32, 3, padding=1, bias=True,
                                    device='cpu', dtype=torch.float32)
            self.heads = nn.ModuleDict({str(scale): nn.Conv2d(
                32, channels, 1, bias=True, device='cpu', dtype=torch.float32)
                for scale, _, channels in SITES})
            for head in self.heads.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        need(sum(p.numel() for p in self.parameters()) == ADAPTER_PARAMETERS,
             'Spatial adapter must have exactly 128288 parameters')
        self.eval()

    def validate_maps(self, maps):
        need(isinstance(maps, Mapping) and set(maps) == {s for s, _, _ in SITES},
             'Maps must have exactly integer keys 64,32,16,8')
        batch = None
        device = self.shared.weight.device
        need(all(p.dtype == torch.float32 and p.device == device for p in self.parameters()),
             'All spatial master parameters must remain FP32 on one device')
        for scale, _, _ in SITES:
            value = maps[scale]
            need(isinstance(value, torch.Tensor) and value.ndim == 4
                 and value.shape[1:] == (42, scale, scale) and value.shape[0] > 0,
                 'Expected one [N,42,S,S] map at each fixed scale')
            need(value.dtype == torch.float32 and value.device == device
                 and not value.requires_grad and value.grad_fn is None
                 and bool(torch.isfinite(value).all()),
                 'Maps must be finite, detached FP32 on the adapter device')
            batch = value.shape[0] if batch is None else batch
            need(value.shape[0] == batch, 'Every map must have the same batch size')
        return batch

    def residual(self, condition, scale, native):
        expected = {s: channels for s, _, channels in SITES}
        need(scale in expected and native.ndim == 4
             and tuple(native.shape[1:]) == (expected[scale], scale, scale)
             and tuple(condition.shape) == (native.shape[0], 42, scale, scale),
             'Actual native encoder output/map shape differs from the frozen four sites')
        need(condition.dtype == torch.float32 and not condition.requires_grad
             and condition.grad_fn is None and condition.device == native.device
             and condition.device == self.shared.weight.device,
             'Condition must be an explicit detached FP32 tensor on the native device')
        with torch.autocast(device_type=condition.device.type, enabled=False):
            hidden = F.silu(self.shared(condition))
            residual = self.heads[str(scale)](hidden)
        return residual.to(dtype=native.dtype)


class EncoderSpatialRoute:
    """Bind four container forwards; checkpoint inputs include each actual map.

    No module.current_condition is read by forward or recomputation.  Bindings
    are serial and temporary.  Native LoRA switches must remain fixed through
    backward; a changed switch is a hard error, not a silent recomputation.
    """

    def __init__(self, unet, adapter, *, native_lora=None):
        self.unet = unet
        self.adapter = adapter
        self.native_lora = dict(native_lora or {})
        self.sites = {scale: unet.get_submodule(f'input_blocks.{index}')
                      for scale, index, _ in SITES}
        self._bound = False

    def _check_native_flags(self, expected):
        actual = tuple(bool(module.enabled) for module in self.native_lora.values())
        need(actual == expected,
             'Native LoRA enabled flags changed between explicit forward and recomputation')

    def _make_forward(self, original, scale, condition, flags, trace):
        # This function, passed to checkpoint, has condition as an explicit
        # tensor argument.  Neither the condition nor original callable comes
        # from the later bind scope or a module attribute during backward.
        receipt = None
        if trace is not None:
            receipt = dict(site=f'input_blocks.{dict((s, i) for s, i, _ in SITES)[scale]}',
                           actual_captured_map_sha256=tensor_sha256(condition),
                           actual_captured_map_row_sha256=[tensor_sha256(row[None]) for row in condition],
                           actual_map_rows_identical=all(torch.equal(row, condition[0]) for row in condition),
                           native_lora_enabled_all=all(flags), native_projection_count=len(flags))

        def explicit(hidden, embedding, context, condition_tensor):
            self._check_native_flags(flags)
            entry = None
            if trace is not None:
                entry = dict(scale=scale, input_shape=list(hidden.shape),
                             map_shape=list(condition_tensor.shape),
                             explicit_checkpoint_map=True, **receipt)
                trace.append(entry)
            native = original(hidden, embedding, context)
            if entry is not None:
                entry['native_shape'] = list(native.shape)
            residual = self.adapter.residual(condition_tensor, scale, native)
            return ExactResidualAdd.apply(native, residual)

        def forward(hidden, embedding, context=None):
            need(hidden.shape[0] == condition.shape[0], 'Native/map batch mismatch')
            if torch.is_grad_enabled():
                return checkpoint(explicit, hidden, embedding, context, condition,
                                  use_reentrant=False, preserve_rng_state=True)
            return explicit(hidden, embedding, context, condition)
        return forward

    @contextmanager
    def bind(self, maps, *, enabled=True, trace=None):
        need(not self._bound, 'Overlapping spatial bindings are forbidden')
        captured = None
        if enabled:
            self.adapter.validate_maps(maps)
            # Freeze the caller-owned input values for this graph.  A later
            # binding or mutation cannot substitute another example's maps.
            captured = {s: maps[s].detach().clone() for s, _, _ in SITES}
        previous = {s: block.forward for s, block in self.sites.items()}
        instance_forwards = {s: ('forward' in block.__dict__, block.__dict__.get('forward'))
                             for s, block in self.sites.items()}
        flags = tuple(bool(module.enabled) for module in self.native_lora.values())
        self._bound = True
        try:
            if enabled:
                for scale, block in self.sites.items():
                    block.forward = self._make_forward(previous[scale], scale,
                                                       captured[scale], flags, trace)
            yield
        finally:
            if enabled:
                for scale, block in self.sites.items():
                    had_instance_forward, original_instance_forward = instance_forwards[scale]
                    if had_instance_forward:
                        block.forward = original_instance_forward
                    elif 'forward' in block.__dict__:
                        delattr(block, 'forward')
            self._bound = False

    def forward_with_maps(self, x, timesteps, context, maps, *, enabled=True, trace=None):
        """Explicit new entry point; native latent+inpaint input stays 9 channels."""
        need(x.ndim == 4 and x.shape[1:] == (9, 64, 64),
             'Native SD2 inpaint input must remain [N,9,64,64]')
        if enabled:
            need(self.adapter.validate_maps(maps) == x.shape[0], 'Input/map batch differs')
        with self.bind(maps, enabled=enabled, trace=trace):
            return self.unet(x, timesteps=timesteps, context=context)


def verify_native_layout(unet):
    """Check the real source-derived SD2 topology without a model forward."""
    need(unet.in_channels == 9 and unet.model_channels == 320
         and tuple(unet.channel_mult) == (1, 2, 4, 4)
         and tuple(unet.num_res_blocks) == (2, 2, 2, 2)
         and len(unet.input_blocks) == 12,
         'Only the frozen CLFA SD2 inpaint topology is supported')
    first = unet.get_submodule('input_blocks.0.0')
    need(isinstance(first, nn.Conv2d) and first.in_channels == 9
         and first.out_channels == 320 and first.kernel_size == (3, 3),
         'Native 9-channel input convolution changed')
    for scale, index, channels in SITES:
        block = unet.get_submodule(f'input_blocks.{index}')
        need(type(block).__name__ == 'TimestepEmbedSequential'
             and type(block[0]).__name__ == 'ResBlock'
             and block[0].out_channels == channels,
             f'Actual encoder site input_blocks.{index} differs at scale {scale}')


def assert_trainable_scope(unet, named):
    spatial = {n: p for n, p in named.items() if n.startswith('spatial.')}
    lora = {n: p for n, p in named.items() if n.startswith('lora_native.')}
    need(len(spatial) == 10 and len(lora) == 256 and len(named) == 266
         and sum(p.numel() for p in spatial.values()) == ADAPTER_PARAMETERS
         and sum(p.numel() for p in lora.values()) == LORA_PARAMETERS
         and sum(p.numel() for p in named.values()) == JOINT_PARAMETERS,
         'Exact 10+256 tensors / 128288+829952 parameter whitelist required')
    expected = {id(p) for p in named.values()}
    need(len(expected) == len(named)
         and {id(p) for p in unet.parameters() if p.requires_grad} == expected,
         'Trainable tensors escape the exact spatial/native-LoRA union')


def install(unet, *, seed=20261030):
    """Require frozen clean G0, inject native LoRA, then register spatial G.

    LoRA inject() does NOT freeze the whole generator.  The caller must freeze
    G0 first.  This function rejects old E/LoRA branches and old checkpoints.
    The returned route owns references to the actual installed native wrappers.
    """
    from course.diffusion_sft_v1.lora import inject, adapters

    verify_native_layout(unet)
    need(not unet.training and not any(p.requires_grad for p in unet.parameters()),
         'Caller must freeze clean G0 and put it in eval mode BEFORE installation')
    need(not hasattr(unet, REGISTRATION_NAME)
         and not any(type(m).__name__ in ('LoRALinear', 'ESideBranch', 'LastEBranch')
                     or n.endswith(('e_sideprobe_branch', 'e_dualsite_branch', 'e_dualsite_last_branch'))
                     for n, m in unet.named_modules()),
         'A clean G0 without any previous E/LoRA/spatial branch is required')
    original = {name: module for name, module in unet.named_modules()
                if type(module).__name__ in ('CrossAttention', 'MemoryEfficientCrossAttention')}
    need(len(original) == 32, 'Expected exactly 32 original native attention modules')
    projections = inject(unet, rank=4, alpha=4., seed=seed)
    wrapped = adapters(unet)
    expected_names = {name + '.' + child for name in original
                      for child in ('to_q', 'to_k', 'to_v', 'to_out.0')}
    need(len(projections) == 128 and set(projections) == set(wrapped) == expected_names,
         'Only the exact 128 native attention projections may receive LoRA')
    for name, module in original.items():
        for child in ('to_q', 'to_k', 'to_v', 'to_out.0'):
            need(unet.get_submodule(name + '.' + child) is wrapped[name + '.' + child],
                 'Native attention reference is detached from its installed LoRA')
    adapter = SpatialConditionAdapter(seed=seed).to(first_parameter_device(unet))
    unet.add_module(REGISTRATION_NAME, adapter)
    unet.eval()
    named = {'spatial.' + n: p for n, p in adapter.named_parameters()}
    named.update({f'lora_native.{name}.{part}': getattr(module, part)
                  for name, module in wrapped.items() for part in ('A', 'B')})
    assert_trainable_scope(unet, named)
    route = EncoderSpatialRoute(unet, adapter, native_lora=wrapped)
    route.installation = dict(
        order=['caller_frozen_clean_G0', 'native_LoRA', 'spatial_adapter'],
        native_input_channels=9, native_attention_count=32, native_projection_count=128,
        spatial_parameter_count=ADAPTER_PARAMETERS, native_lora_parameter_count=LORA_PARAMETERS,
        joint_parameter_count=JOINT_PARAMETERS,
        sites=[dict(path=f'input_blocks.{index}', scale=scale, channels=channels)
               for scale, index, channels in SITES],
        old_E63_Runtime_compatible=False, old_checkpoint_compatible=False,
        original_files_modified=False)
    return route, named


def first_parameter_device(module):
    return next(module.parameters()).device
