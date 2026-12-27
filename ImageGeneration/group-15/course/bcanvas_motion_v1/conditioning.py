"""G-owned E63 residual for an SD2-style UNet ``time_embed`` output.

This module does not load models, register itself inside the base UNet, change
attention, or alter the sampler. The default statistics below are explicit
engineering constants, not calibrated population statistics. CPU fixture
checks establish the interface only; they do not establish motion quality.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import threading
from typing import Iterator, Sequence
import weakref

import torch
from torch import Tensor, nn


_INSTALLATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_INSTALLATION_LOCK = threading.RLock()


class _ExactResidualAdd(torch.autograd.Function):
    """Preserve base bits for zero residuals and retain the addition gradient."""

    @staticmethod
    def forward(ctx, base: Tensor, residual: Tensor) -> Tensor:
        # Ordinary +0 can change a negative zero. Selecting base in zero entries
        # preserves those bits without cutting the zero-last-layer gradient.
        return torch.where(residual == 0, base, base + residual)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        return gradient, gradient


@dataclass(frozen=True)
class _Condition:
    enabled: bool
    e63: Tensor | None


class MotionTimeHandle:
    """Removable installation; ``close`` is idempotent outside a scope."""

    def __init__(self, adapter: "MotionTimeAdapter", target: nn.Module, hook):
        self._adapter = weakref.ref(adapter)
        self._target = weakref.ref(target)
        self._hook = hook
        self._finalizer = weakref.finalize(adapter, hook.remove)
        self.closed = False

    def close(self) -> None:
        adapter = self._adapter()
        with _INSTALLATION_LOCK:
            if self.closed:
                return
            if adapter is not None and adapter._active_scopes:
                raise RuntimeError("Cannot remove the motion hook inside an active condition scope")
            self._hook.remove()
            self._finalizer.detach()
            target = self._target()
            if target is not None:
                current = _INSTALLATIONS.get(target)
                if current is not None and current() is self:
                    del _INSTALLATIONS[target]
            if adapter is not None:
                adapter._installed = None
            self.closed = True

    remove = close

    def __enter__(self) -> "MotionTimeHandle":
        if self.closed:
            raise RuntimeError("Motion hook is already closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class MotionTimeAdapter(nn.Module):
    """Frozen-E63 -> fixed normalization -> MLP -> time-embedding residual.

    Install once on ``unet.time_embed``. With no condition scope the hook returns
    its original output object. A scope's E input is detached and cloned. Batches,
    devices and dtypes must match exactly; callers must explicitly duplicate E
    when their UNet invocation duplicates the batch for classifier-free guidance.
    The adapter must be moved to the UNet's device/dtype explicitly by the caller.
    """

    e_dim = 63

    def __init__(
        self,
        time_embed_dim: int,
        hidden_dim: int = 128,
        *,
        mean: Sequence[float] | Tensor | None = None,
        scale: Sequence[float] | Tensor | None = None,
        initialization_seed: int = 20261029,
    ):
        super().__init__()
        if type(time_embed_dim) is not int or time_embed_dim <= 0:
            raise ValueError("time_embed_dim must be a positive integer")
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if type(initialization_seed) is not int:
            raise ValueError("initialization_seed must be an integer")
        self.time_embed_dim = time_embed_dim
        self.hidden_dim = hidden_dim
        self.initialization_seed = initialization_seed
        self.statistics_origin = (
            "explicit caller-provided fixed constants"
            if mean is not None or scale is not None
            else "engineering constants; not calibrated population statistics"
        )
        fixed_mean = torch.zeros(self.e_dim, dtype=torch.float32, device="cpu") if mean is None else torch.as_tensor(mean, dtype=torch.float32, device="cpu").detach().clone()
        fixed_scale = torch.tensor([1.0] * 60 + [1.0, 0.5, 0.5], dtype=torch.float32, device="cpu") if scale is None else torch.as_tensor(scale, dtype=torch.float32, device="cpu").detach().clone()
        if fixed_mean.shape != (self.e_dim,) or fixed_scale.shape != (self.e_dim,):
            raise ValueError("Fixed mean and scale must each have exactly 63 entries")
        if not torch.isfinite(fixed_mean).all() or not torch.isfinite(fixed_scale).all() or not (fixed_scale > 0).all():
            raise ValueError("Fixed statistics must be finite and scale must be positive")
        self.register_buffer("mean", fixed_mean, persistent=True)
        self.register_buffer("scale", fixed_scale, persistent=True)

        # Avoid torch.manual_seed(), which also seeds CUDA. Linear initialization
        # occurs on CPU under a private generator state and restores the CPU RNG.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(initialization_seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(generator.get_state())
            self.input_projection = nn.Linear(self.e_dim, hidden_dim, device="cpu", dtype=torch.float32)
            self.output_projection = nn.Linear(hidden_dim, time_embed_dim, device="cpu", dtype=torch.float32)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.activation = nn.SiLU()
        self._scope: ContextVar[_Condition | None] = ContextVar(
            "bcanvas_motion_e63_" + str(id(self)), default=None
        )
        self._active_scopes = 0
        self._installed: MotionTimeHandle | None = None

    def configuration(self) -> dict:
        """JSON-compatible construction metadata; state_dict stores fixed buffers."""
        return dict(
            schema="bcanvas_motion_time_adapter_v1",
            route="detached E63 -> fixed normalization -> SiLU MLP -> time_embed residual",
            e_dim=self.e_dim,
            hidden_dim=self.hidden_dim,
            time_embed_dim=self.time_embed_dim,
            initialization_seed=self.initialization_seed,
            statistics_origin=self.statistics_origin,
            mean=self.mean.detach().cpu().tolist(),
            scale=self.scale.detach().cpu().tolist(),
            automatic_batch_broadcast=False,
        )

    def _validate_e(self, e63: Tensor) -> None:
        if not isinstance(e63, Tensor) or e63.ndim != 2 or e63.shape[1] != self.e_dim or e63.shape[0] == 0:
            raise ValueError("E must be a nonempty [batch, 63] tensor")
        if e63.device != self.mean.device or e63.dtype != self.mean.dtype:
            raise ValueError("E device and dtype must exactly match the adapter")
        if not torch.isfinite(e63).all():
            raise ValueError("E must contain only finite values")

    def forward(self, e63: Tensor) -> Tensor:
        self._validate_e(e63)
        normalized = (e63.detach() - self.mean) / self.scale
        return self.output_projection(self.activation(self.input_projection(normalized)))

    def install(self, unet: nn.Module) -> MotionTimeHandle:
        """Install on the actual time_embed module without changing base state_dict."""
        target = getattr(unet, "time_embed", None)
        if not isinstance(target, nn.Module):
            raise ValueError("UNet must expose an nn.Module time_embed")
        with _INSTALLATION_LOCK:
            if self._installed is not None or self._active_scopes:
                raise RuntimeError("This adapter already has a live installation or scope")
            existing = _INSTALLATIONS.get(target)
            if existing is not None and existing() is not None and not existing().closed:
                raise RuntimeError("A motion adapter is already installed on this time_embed")
            adapter_ref = weakref.ref(self)

            def hook(module, inputs, output):
                adapter = adapter_ref()
                if adapter is None:
                    return output
                condition = adapter._scope.get()
                if condition is None or not condition.enabled:
                    return output
                if not isinstance(output, Tensor) or output.ndim != 2 or output.shape[1] != adapter.time_embed_dim:
                    raise ValueError("time_embed output must be [batch, time_embed_dim]")
                if output.device != adapter.mean.device or output.dtype != adapter.mean.dtype:
                    raise ValueError("time_embed device and dtype must exactly match the adapter")
                if output.shape[0] != condition.e63.shape[0]:
                    raise ValueError("E batch must exactly match time_embed batch; no implicit CFG broadcast")
                return _ExactResidualAdd.apply(output, adapter(condition.e63))

            registration = target.register_forward_hook(hook)
            handle = MotionTimeHandle(self, target, registration)
            self._installed = handle
            _INSTALLATIONS[target] = weakref.ref(handle)
            return handle

    @contextmanager
    def condition(self, e63: Tensor | None = None, *, enabled: bool = True) -> Iterator["MotionTimeAdapter"]:
        """Supply E only for the enclosed calls and clear it even after exceptions."""
        if type(enabled) is not bool:
            raise ValueError("enabled must be a bool")
        if self._scope.get() is not None:
            raise RuntimeError("Nested motion condition scopes are not supported")
        with _INSTALLATION_LOCK:
            if self._installed is None or self._installed.closed:
                raise RuntimeError("Install the adapter before entering a condition scope")
            if enabled:
                self._validate_e(e63)
                scoped_e = e63.detach().clone()
            else:
                scoped_e = None
            token = self._scope.set(_Condition(enabled, scoped_e))
            self._active_scopes += 1
        try:
            yield self
        finally:
            self._scope.reset(token)
            with _INSTALLATION_LOCK:
                self._active_scopes -= 1
