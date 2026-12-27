"""One frozen middle-attn2 plus independent continuous-E residual.

The E tensor is an explicit checkpoint input. No ambient E state is read
during recomputation, and zero terminal output does not bypass autograd.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

PATH = 'middle_block.1.transformer_blocks.0'
GROUPS = ((0, 51), (51, 60), (60, 63))
PARAMETERS = 155648


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
                          + value.view(torch.uint8).numpy().tobytes()).hexdigest()


class ExactResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, native, residual):
        # Preserve even signed-zero bytes at initial G0, while backward still
        # sends the loss to the zero-output trainable terminal projection.
        if int(residual.detach().count_nonzero()) == 0:
            return native.clone()
        return native + residual

    @staticmethod
    def backward(ctx, gradient):
        return gradient, gradient


class ESideBranch(nn.Module):
    def __init__(self, block, normalization, *, seed=20261030):
        super().__init__()
        attn = block.attn2
        need(tuple(attn.to_q.weight.shape) == (1280, 1280)
             and tuple(attn.to_k.weight.shape) == (1280, 1024)
             and tuple(attn.to_v.weight.shape) == (1280, 1024)
             and attn.heads == 20, 'Actual middle Q/K/V shape differs')
        need(not any(p.requires_grad for p in attn.parameters()), 'Original QKV/output must remain frozen')
        # Bypass nn.Module registration for references already owned by G0.
        object.__setattr__(self, '_block', block)
        object.__setattr__(self, '_attn', attn)
        object.__setattr__(self, '_bound', False)
        self.register_buffer('mean', torch.tensor(normalization['mean_fp32'], dtype=torch.float32, device='cpu'))
        self.register_buffer('group_rms', torch.tensor(normalization['group_rms_fp32'], dtype=torch.float32, device='cpu'))
        need(self.mean.shape == (63,) and self.group_rms.shape == (3,)
             and bool(torch.isfinite(self.mean).all())
             and bool(torch.isfinite(self.group_rms).all() and (self.group_rms > 0).all()),
             'Frozen TRAIN-only normalizer is invalid')
        with torch.random.fork_rng(devices=[]):
            private = torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(private.get_state())
            self.tokenizers = nn.ModuleList(nn.Linear(end-start, 2048, device='cpu', dtype=torch.float32)
                                           for start, end in GROUPS)
            self.lowrank_A = nn.Linear(1280, 8, bias=False, device='cpu', dtype=torch.float32)
            self.lowrank_B = nn.Linear(8, 1280, bias=False, device='cpu', dtype=torch.float32)
            nn.init.zeros_(self.lowrank_B.weight)
        need(sum(p.numel() for p in self.parameters()) == PARAMETERS, 'Unexpected new parameter count')
        self.eval()

    def normalized(self, E):
        need(E.ndim == 2 and E.shape[1] == 63 and E.dtype == torch.float32
             and not E.requires_grad and bool(torch.isfinite(E).all()), 'Detached finite FP32 E63 required')
        centered = E - self.mean
        return [centered[:, start:end] / self.group_rms[i]
                for i, (start, end) in enumerate(GROUPS)]

    def encode_E(self, E):
        tokens = torch.cat([mapper(x).reshape(E.shape[0], 2, 1024)
                            for mapper, x in zip(self.tokenizers, self.normalized(E))], dim=1)
        attn = self._attn
        return tokens, attn.to_k(tokens), attn.to_v(tokens)

    def attention(self, h, E):
        need(h.ndim == 3 and h.shape[-1] == 1280 and h.shape[0] == E.shape[0],
             'One E per hidden query batch row required')
        tokens, k, v = self.encode_E(E)
        attn = self._attn
        q = attn.to_q(h)
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], 20, 64).transpose(1, 2)
        qh, kh, vh = heads(q), heads(k), heads(v)
        # This six-token softmax never replaces/extends the native 77-token one.
        weights = (qh.float() @ kh.float().transpose(-1, -2) / math.sqrt(64)).softmax(-1)
        merged = (weights @ vh.float()).transpose(1, 2).contiguous().reshape(h.shape[0], h.shape[1], 1280)
        return self.lowrank_B(self.lowrank_A(merged)), (tokens, k, v, weights)

    def _explicit(self, x, context, E):
        block = self._block
        x1 = block.attn1(block.norm1(x), context=context if block.disable_self_attn else None) + x
        h = block.norm2(x1)
        native = block.attn2(h, context=context) + x1
        residual, _ = self.attention(h, E)
        x2 = ExactResidualAdd.apply(native, residual)
        return block.ff(block.norm3(x2)) + x2

    @contextmanager
    def bind(self, E, *, enabled=True, trace=None):
        """Restore forward immediately; backward retains explicit E, not scope."""
        need(not self._bound, 'Overlapping middle E bindings are forbidden')
        block = self._block
        previous = block.forward
        captured_E = E.detach().clone() if E is not None else None
        if enabled:
            need(captured_E is not None, 'Enabled branch requires explicit E')
            self.normalized(captured_E)
        self._bound = True
        if enabled:
            function = self._explicit
            def forward(x, context=None):
                need(x.shape[0] == captured_E.shape[0], 'Actual query/E batch mismatch')
                if trace is not None:
                    trace.append(dict(query_shape=list(x.shape), E_shape=list(captured_E.shape),
                        text_shape=list(context.shape), explicit_checkpoint_E=True,
                        actual_captured_E_sha256=digest(captured_E),
                        actual_captured_E_row_sha256=[digest(row[None]) for row in captured_E],
                        actual_E_rows_identical=all(torch.equal(row, captured_E[0]) for row in captured_E)))
                if torch.is_grad_enabled():
                    return checkpoint(function, x, context, captured_E,
                                      use_reentrant=False, preserve_rng_state=True)
                return function(x, context, captured_E)
            block.forward = forward
        try:
            yield
        finally:
            block.forward = previous
            self._bound = False


def install(unet, normalization, *, seed=20261030):
    need(not any(type(m).__name__ == 'LoRALinear' for m in unet.modules()), 'No old/new LoRA may be installed')
    block = unet.get_submodule(PATH)
    need(not hasattr(block, 'e_sideprobe_branch'), 'Branch already installed')
    branch = ESideBranch(block, normalization, seed=seed).to(block.norm2.weight.device)
    block.add_module('e_sideprobe_branch', branch)
    named = {'e_side.' + n: p for n, p in branch.named_parameters()}
    need(len(named) == 8 and sum(p.numel() for p in named.values()) == PARAMETERS, 'Exact eight trainable tensors required')
    return branch, named
