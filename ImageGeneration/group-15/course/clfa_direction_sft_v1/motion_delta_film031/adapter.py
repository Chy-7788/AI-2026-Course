"""Four direct, zero-initialized global FiLM heads in the original SD2 G.

Input is a caller-verified TRAIN-standardized LP21 post-stitch displacement,
flattened point-major xyz to 63 numbers.  There is no map convolution, shared
hidden layer, hidden/time gate, teacher renderer, crop or model loading here.
The four sites are encoder container OUTPUTS, after their native ResBlock and
any attention; this does not replace or edit a ResBlock's internal norm.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from course.clfa_direction_sft_v1.lp_spatial_condition006.adapter import (
    ExactResidualAdd, SITES, need, tensor_sha256, verify_native_layout,
)

CONDITION_DIM = 63
CONDITION_KIND = 'LP21_post_stitch_D_minus_B_kp_source_TRAIN_standardized_point_major_xyz'
REGISTRATION_NAME = 'motion_delta_film031'
FILM_PARAMETERS = 450560
FILM_TENSORS = 8
LORA_PARAMETERS = 829952
LORA_TENSORS = 256
JOINT_PARAMETERS = 1280512
JOINT_TENSORS = 264


class MotionDeltaFiLM(nn.Module):
    """delta -> (gamma, beta) per channel, broadcast over native H and W."""

    def __init__(self, *, seed=20261030):
        super().__init__()
        # Constructors use only a private CPU RNG stream.  Every terminal
        # parameter is then zeroed; there is no zero x zero trainable chain.
        with torch.random.fork_rng(devices=[]):
            private = torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(private.get_state())
            self.heads = nn.ModuleDict({str(scale): nn.Linear(
                CONDITION_DIM, 2 * channels, bias=True,
                device='cpu', dtype=torch.float32)
                for scale, _, channels in SITES})
            for head in self.heads.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        need(sum(p.numel() for p in self.parameters()) == FILM_PARAMETERS
             and len(list(self.parameters())) == FILM_TENSORS
             and all(int(p.detach().count_nonzero()) == 0 for p in self.parameters()),
             'Exactly eight all-zero FiLM tensors / 450560 parameters required')
        self.eval()

    def validate_condition(self, condition):
        device = self.heads[str(SITES[0][0])].weight.device
        need(all(p.dtype == torch.float32 and p.device == device
                 for p in self.parameters()),
             'FiLM master parameters must remain FP32 on one device')
        need(isinstance(condition, torch.Tensor) and condition.ndim == 2
             and condition.shape[0] > 0 and condition.shape[1] == CONDITION_DIM
             and condition.dtype == torch.float32 and condition.device == device
             and not condition.requires_grad and condition.grad_fn is None
             and bool(torch.isfinite(condition).all()),
             'Caller-verified standardized condition must be detached finite FP32 [N,63]')
        # The separate bound preparation/loader validates TRAIN-only statistics
        # and point order.  A tensor alone cannot prove its normalization origin.
        return condition.shape[0]

    def residual(self, condition, scale, native, trace_entry=None):
        channels = {s: c for s, _, c in SITES}
        need(scale in channels and native.ndim == 4
             and native.shape[1:] == (channels[scale], scale, scale)
             and native.device == condition.device
             and self.validate_condition(condition) == native.shape[0],
             'Actual native FiLM container output and explicit condition differ')
        with torch.autocast(device_type=native.device.type, enabled=False):
            coefficients = F.linear(condition.float(), self.heads[str(scale)].weight,
                                    self.heads[str(scale)].bias)
            gamma, beta = coefficients.chunk(2, dim=1)
            gamma = gamma[:, :, None, None]
            beta = beta[:, :, None, None]
            residual = gamma * native.float() + beta
        need(bool(torch.isfinite(gamma).all()) and bool(torch.isfinite(beta).all())
             and bool(torch.isfinite(residual).all()), 'Finite FiLM coefficients/residual required')
        residual = residual.to(dtype=native.dtype)
        need(bool(torch.isfinite(residual).all()), 'Native-cast FiLM residual must remain finite')
        if trace_entry is not None:
            trace_entry.update(
                motion_delta_film031=True, FiLM_uses_native_hidden=True,
                FiLM_uses_time_embedding=False,
                gamma_shape=list(gamma.shape), beta_shape=list(beta.shape),
                actual_gamma_min=float(gamma.detach().min()),
                actual_gamma_max=float(gamma.detach().max()),
                actual_gamma_RMS=float(gamma.detach().double().square().mean().sqrt()),
                actual_gamma_max_abs=float(gamma.detach().abs().max()),
                actual_beta_min=float(beta.detach().min()),
                actual_beta_max=float(beta.detach().max()),
                actual_beta_RMS=float(beta.detach().double().square().mean().sqrt()),
                actual_beta_max_abs=float(beta.detach().abs().max()),
                residual_dtype=str(residual.dtype))
        return residual


class EncoderFiLMRoute:
    """Temporarily bind four native container forwards with explicit delta.

    The actual condition, native callable and LoRA flags are graph-owned and
    survive scope restoration for nonreentrant backward recomputation.  No
    mutable current_condition attribute is read by forward or recomputation.
    """

    def __init__(self, unet, adapter, *, native_lora):
        self.unet = unet
        self.adapter = adapter
        self.native_lora = dict(native_lora)
        self.sites = {scale: unet.get_submodule(f'input_blocks.{index}')
                      for scale, index, _ in SITES}
        self._bound = False

    def _check_native_flags(self, expected):
        actual = tuple(bool(module.enabled) for module in self.native_lora.values())
        need(actual == expected,
             'Native LoRA flags changed between FiLM forward and checkpoint replay')

    def _make_forward(self, original_forward, scale, condition, flags, trace):
        receipt = None
        if trace is not None:
            receipt = dict(
                site=f'input_blocks.{dict((s, i) for s, i, _ in SITES)[scale]}',
                condition_kind=CONDITION_KIND,
                actual_captured_condition_sha256=tensor_sha256(condition),
                actual_captured_condition_row_sha256=[tensor_sha256(row[None]) for row in condition],
                actual_condition_rows_identical=all(torch.equal(row, condition[0]) for row in condition),
                actual_condition_min=float(condition.detach().min()),
                actual_condition_max=float(condition.detach().max()),
                actual_condition_RMS=float(condition.detach().double().square().mean().sqrt()),
                native_lora_enabled_all=all(flags), native_projection_count=len(flags))

        def explicit(hidden, embedding, context, condition_tensor):
            self._check_native_flags(flags)
            entry = None
            if trace is not None:
                entry = dict(scale=scale, input_shape=list(hidden.shape),
                             condition_shape=list(condition_tensor.shape),
                             explicit_checkpoint_delta=True,
                             explicit_checkpoint_native_time_embedding=True, **receipt)
                trace.append(entry)
            native = original_forward(hidden, embedding, context)
            if entry is not None:
                entry['native_shape'] = list(native.shape)
            residual = self.adapter.residual(condition_tensor, scale, native, entry)
            # At initial zero heads return native.clone(), preserving even
            # signed-zero bytes, while backward still reaches both FiLM heads.
            return ExactResidualAdd.apply(native, residual)

        def forward(hidden, embedding, context=None):
            need(hidden.shape[0] == condition.shape[0]
                 and embedding.shape == (hidden.shape[0], 1280),
                 'Explicit native/delta/time-embedding batch match required')
            if torch.is_grad_enabled():
                return checkpoint(explicit, hidden, embedding, context, condition,
                                  use_reentrant=False, preserve_rng_state=True)
            return explicit(hidden, embedding, context, condition)
        return forward

    @contextmanager
    def bind(self, condition, *, enabled=True, trace=None):
        need(type(enabled) is bool and not self._bound,
             'One explicit serial FiLM binding is required')
        captured = None
        if enabled:
            self.adapter.validate_condition(condition)
            captured = condition.detach().clone()
        previous = {scale: block.forward for scale, block in self.sites.items()}
        instance_forwards = {
            scale: ('forward' in block.__dict__, block.__dict__.get('forward'))
            for scale, block in self.sites.items()}
        flags = tuple(bool(module.enabled) for module in self.native_lora.values())
        self._bound = True
        try:
            if enabled:
                for scale, block in self.sites.items():
                    block.forward = self._make_forward(previous[scale], scale, captured, flags, trace)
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


def assert_trainable_scope(unet, named):
    need(isinstance(named, Mapping), 'An explicit named G trainable mapping is required')
    film = {n: p for n, p in named.items() if n.startswith('film.')}
    lora = {n: p for n, p in named.items() if n.startswith('lora_native.')}
    expected = {}
    for scale, _, channels in SITES:
        expected[f'film.heads.{scale}.weight'] = (2 * channels, CONDITION_DIM)
        expected[f'film.heads.{scale}.bias'] = (2 * channels,)
    need(set(film) == set(expected)
         and all(tuple(film[n].shape) == shape for n, shape in expected.items())
         and len(film) == FILM_TENSORS and sum(p.numel() for p in film.values()) == FILM_PARAMETERS
         and len(lora) == LORA_TENSORS and sum(p.numel() for p in lora.values()) == LORA_PARAMETERS
         and len(named) == JOINT_TENSORS and sum(p.numel() for p in named.values()) == JOINT_PARAMETERS,
         'Exact FiLM8 / 450560 plus native-LoRA256 / 829952 whitelist required')
    need(len({id(p) for p in named.values()}) == JOINT_TENSORS
         and {id(p) for p in unet.parameters() if p.requires_grad} == {id(p) for p in named.values()},
         'Whole UNet trainable whitelist must equal 264 unique FiLM/native-LoRA tensors')


def install(unet, *, seed=20261030):
    """Fresh native LoRA first, then four zero heads; no old branch installed."""
    from course.diffusion_sft_v1.lora import inject, adapters

    need(seed == 20261030, 'Fixed private initialization seed required')
    verify_native_layout(unet)
    need(not unet.training and not any(p.requires_grad for p in unet.parameters()),
         'Caller must freeze the entire clean G0 in eval mode before installation')
    forbidden_types = {'LoRALinear', 'ESideBranch', 'LastEBranch',
                       'SpatialConditionAdapter', 'GatedSpatialAdapter', 'MotionDeltaFiLM'}
    need(not hasattr(unet, REGISTRATION_NAME)
         and not hasattr(unet, 'lp_spatial_condition006')
         and not any(type(module).__name__ in forbidden_types
                     or name.endswith(('e_sideprobe_branch', 'e_dualsite_branch', 'e_dualsite_last_branch'))
                     for name, module in unet.named_modules()),
         'Clean G0 without existing E, map, gate, FiLM or LoRA routes is required')
    original_attention = {name: module for name, module in unet.named_modules()
                          if type(module).__name__ in ('CrossAttention', 'MemoryEfficientCrossAttention')}
    need(len(original_attention) == 32, 'Exactly 32 original native attention modules required')
    # Same call and order as original spatial006: FiLM construction must not
    # precede or perturb the private native-LoRA initialization stream.
    projections = inject(unet, rank=4, alpha=4., seed=seed)
    wrapped = adapters(unet)
    expected_names = {name + '.' + child for name in original_attention
                      for child in ('to_q', 'to_k', 'to_v', 'to_out.0')}
    need(len(projections) == 128 and set(projections) == set(wrapped) == expected_names,
         'Only exact 128 original attention projections may receive native LoRA')
    for name in original_attention:
        for child in ('to_q', 'to_k', 'to_v', 'to_out.0'):
            need(unet.get_submodule(name + '.' + child) is wrapped[name + '.' + child],
                 'Actual native attention reference must use its installed LoRA wrapper')
    adapter = MotionDeltaFiLM(seed=seed).to(next(unet.parameters()).device)
    unet.add_module(REGISTRATION_NAME, adapter)
    unet.eval()
    named = {'film.' + name: p for name, p in adapter.named_parameters()}
    named.update({f'lora_native.{name}.{part}': getattr(module, part)
                  for name, module in wrapped.items() for part in ('A', 'B')})
    assert_trainable_scope(unet, named)
    route = EncoderFiLMRoute(unet, adapter, native_lora=wrapped)
    route.installation = dict(
        order=['caller_frozen_clean_G0', 'same_native_LoRA', 'four_direct_zero_FiLM_heads'],
        condition_kind=CONDITION_KIND, condition_dim=CONDITION_DIM,
        native_input_channels=9, native_attention_count=32, native_projection_count=128,
        film_tensors=FILM_TENSORS, film_parameters=FILM_PARAMETERS,
        native_lora_tensors=LORA_TENSORS, native_lora_parameters=LORA_PARAMETERS,
        joint_tensors=JOINT_TENSORS, joint_parameters=JOINT_PARAMETERS,
        sites=[dict(path=f'input_blocks.{index}', scale=scale, channels=channels,
                    injection='native_encoder_container_output')
               for scale, index, channels in SITES],
        map_route_installed=False, hidden_time_gate_installed=False,
        shared_hidden_layer=False, FiLM_time_embedding=False,
        old_E63_Runtime_compatible=False, old_checkpoint_compatible=False,
        original_files_modified=False)
    return route, named


def gradient_summary(named, all_gradients):
    """Summarize an already-measured gradient record; do not run backward."""
    values = all_gradients['per_tensor']
    film = {n: v for n, v in values.items() if n.startswith('film.')}
    lora = {n: v for n, v in values.items() if n.startswith('lora_native.')}
    need(set(values) == set(named) and len(film) == FILM_TENSORS and len(lora) == LORA_TENSORS
         and all(math.isfinite(v) and v >= 0 for v in values.values()),
         'All 264 actual per-tensor gradient norms must be finite and nonnegative')
    return dict(per_tensor=film, norm=math.sqrt(sum(v * v for v in film.values())),
                nonzero_tensors=sum(v > 0 for v in film.values()),
                native_lora_norm=math.sqrt(sum(v * v for v in lora.values())),
                native_lora_nonzero_tensors=sum(v > 0 for v in lora.values()))
