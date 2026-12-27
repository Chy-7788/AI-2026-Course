"""NEW155 scoped coefficient operator; no parameter, model or default action.

The four original031 linear heads and ExactResidualAdd route stay unchanged.
Each actual site records coefficient hashes/statistics; four deduplicated full
two-row vector sets permit verification without copying them 46 times.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType

C = .75
FORMULA = 'effective_gamma=.75*tanh(raw_gamma/.75); effective_beta=.75*tanh(raw_beta/.75)'
ARMS = ('uncapped071', 'bounded071')


def need(value, message):
    if not value:
        raise ValueError(message)


def callable_snapshot(adapter):
    return ('residual' in adapter.__dict__, adapter.__dict__.get('residual'),
            type(adapter).residual)


def assert_restored(adapter, before):
    after = callable_snapshot(adapter)
    need(after[0] == before[0] and after[1] is before[1] and after[2] is before[2],
         'Exact155 adapter instance/class residual callable restoration')


@contextmanager
def coefficient_operator(adapter, *, arm):
    """Instrument one actual sample, restoring even on exceptions.

    Uncapped arithmetic exactly matches original031 residual; bounded changes
    only gamma/beta before the same multiply/add/cast. No global monkeypatch.
    """
    import torch
    from torch.nn import functional as F
    from .motion_delta_film031.adapter import MotionDeltaFiLM, SITES
    from .runtime import tensor_sha

    need(type(adapter) is MotionDeltaFiLM and arm in ARMS,
         'Only original031 adapter instance and one fixed155 arm')
    before = callable_snapshot(adapter)
    need(not before[0], 'Do not stack155 or replace another residual override')
    state_keys = tuple(adapter.state_dict())
    parameter_ids = tuple(id(p) for p in adapter.parameters())
    record = dict(schema='bounded_film155_operator_trace_v1', arm=arm, c=C,
        bounded=arm == 'bounded071', formula=FORMULA, actual_site_calls=0,
        vectors={}, restored=False, registered_state_unchanged=False,
        zero_initialization_math='raw=0 => c*tanh(0/c)=0 => residual=0; original ExactResidualAdd preserves native bytes')

    def residual(self, condition, scale, native, trace_entry=None):
        channels = {s: c for s, _, c in SITES}
        need(not torch.is_grad_enabled(), '155 inference only; no backward graph')
        need(scale in channels and native.ndim == 4
             and native.shape[1:] == (channels[scale], scale, scale)
             and native.device == condition.device
             and self.validate_condition(condition) == native.shape[0],
             'Original031 actual native FiLM output and explicit condition')
        with torch.autocast(device_type=native.device.type, enabled=False):
            coefficients = F.linear(condition.float(), self.heads[str(scale)].weight,
                                    self.heads[str(scale)].bias)
            raw_gamma, raw_beta = coefficients.chunk(2, dim=1)
            gamma = C * torch.tanh(raw_gamma / C) if record['bounded'] else raw_gamma
            beta = C * torch.tanh(raw_beta / C) if record['bounded'] else raw_beta
            gamma, beta = gamma[:, :, None, None], beta[:, :, None, None]
            value = gamma * native.float() + beta
        need(all(bool(x.isfinite().all()) for x in (raw_gamma, raw_beta, gamma, beta, value)),
             'Finite155 raw/effective coefficients and residual')
        if record['bounded']:
            need(bool((gamma.abs() <= C).all()) and bool((beta.abs() <= C).all())
                 and bool(((1 + gamma) >= 1-C).all()) and bool(((1+gamma) <= 1+C).all()),
                 'Actual FP32 smooth bound and positive native multiplicative scale')
        value = value.to(dtype=native.dtype)
        need(bool(value.isfinite().all()) and trace_entry is not None,
             'Actual finite native-cast155 residual and original031 trace required')
        tensors = dict(raw_gamma=raw_gamma, raw_beta=raw_beta,
                       effective_gamma=gamma[:, :, 0, 0], effective_beta=beta[:, :, 0, 0])
        hashes = {key: tensor_sha(tensor) for key, tensor in tensors.items()}
        key = str(scale)
        if key not in record['vectors']:
            record['vectors'][key] = dict(shape=list(raw_gamma.shape), hashes=hashes,
                values={name: tensor.detach().cpu().tolist() for name, tensor in tensors.items()})
        need(record['vectors'][key]['hashes'] == hashes,
             'Every actual site recomputes exactly its own fixed-condition coefficients')
        stats = {}
        for name, tensor in tensors.items():
            stats[name] = dict(min=float(tensor.detach().min()), max=float(tensor.detach().max()),
                RMS=float(tensor.detach().double().square().mean().sqrt()),
                max_abs=float(tensor.detach().abs().max()))
        trace_entry.update(motion_delta_film031=True, FiLM_uses_native_hidden=True,
            FiLM_uses_time_embedding=False, gamma_shape=list(gamma.shape), beta_shape=list(beta.shape),
            actual_gamma_min=stats['effective_gamma']['min'], actual_gamma_max=stats['effective_gamma']['max'],
            actual_gamma_RMS=stats['effective_gamma']['RMS'], actual_gamma_max_abs=stats['effective_gamma']['max_abs'],
            actual_beta_min=stats['effective_beta']['min'], actual_beta_max=stats['effective_beta']['max'],
            actual_beta_RMS=stats['effective_beta']['RMS'], actual_beta_max_abs=stats['effective_beta']['max_abs'],
            residual_dtype=str(value.dtype), operator155_arm=arm, operator155_c=C,
            operator155_vector_key=key, operator155_coefficient_hashes=hashes,
            operator155_coefficient_stats=stats, operator155_bound_checked=record['bounded'])
        record['actual_site_calls'] += 1
        return value

    adapter.residual = MethodType(residual, adapter)
    try:
        yield record
    finally:
        if before[0]:
            adapter.residual = before[1]
        else:
            delattr(adapter, 'residual')
        assert_restored(adapter, before)
        need(tuple(adapter.state_dict()) == state_keys
             and tuple(id(p) for p in adapter.parameters()) == parameter_ids,
             '155 adds no parameter/buffer/module and retains original parameter identity')
        record.update(restored=True, registered_state_unchanged=True)
