"""Original middle E residual plus one shared-token last-decoder residual.

The original ESideBranch initializer is called unchanged before a private
CPU initializer creates only the new last A/B. Both checkpointed blocks take
detached E explicitly. No original source or module global is modified.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import math
import torch
from torch import nn

from .e_sideprobe_branch import ESideBranch, install as install_middle, need

MIDDLE_PATH = 'middle_block.1.transformer_blocks.0'
LAST_PATH = 'output_blocks.11.1.transformer_blocks.0'
PARAMETERS = 160768


class LastEBranch(ESideBranch):
    def __init__(self, block, shared, *, seed):
        nn.Module.__init__(self)
        attn = block.attn2
        need(tuple(attn.to_q.weight.shape) == (320, 320)
             and tuple(attn.to_k.weight.shape) == tuple(attn.to_v.weight.shape) == (320, 1024)
             and attn.heads == 5 and not any(p.requires_grad for p in attn.parameters()),
             'Actual last64 frozen QKV/head interface differs')
        object.__setattr__(self, '_block', block)
        object.__setattr__(self, '_attn', attn)
        object.__setattr__(self, '_shared', shared)
        object.__setattr__(self, '_bound', False)
        private_seed = int.from_bytes(hashlib.sha256(f'E_dualsite_last64|{seed}'.encode()).digest()[:8], 'big')
        with torch.random.fork_rng(devices=[]):
            private = torch.Generator(device='cpu').manual_seed(private_seed)
            torch.set_rng_state(private.get_state())
            self.lowrank_A = nn.Linear(320, 8, bias=False, device='cpu', dtype=torch.float32)
            self.lowrank_B = nn.Linear(8, 320, bias=False, device='cpu', dtype=torch.float32)
            nn.init.zeros_(self.lowrank_B.weight)
        need(sum(p.numel() for p in self.parameters()) == 5120, 'Only two last64 matrices may be new')
        self.eval()

    def normalized(self, E):
        return self._shared.normalized(E)

    def encode_E(self, E):
        shared = self._shared
        tokens = torch.cat([mapper(x).reshape(E.shape[0], 2, 1024)
                            for mapper, x in zip(shared.tokenizers, shared.normalized(E))], dim=1)
        return tokens, self._attn.to_k(tokens), self._attn.to_v(tokens)

    def attention(self, h, E):
        need(h.ndim == 3 and h.shape[-1] == 320 and h.shape[0] == E.shape[0],
             'Actual last64 query/E row interface differs')
        tokens, K, V = self.encode_E(E)
        Q = self._attn.to_q(h)
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], 5, 64).transpose(1, 2)
        weights = (heads(Q).float() @ heads(K).float().transpose(-1, -2) / math.sqrt(64)).softmax(-1)
        merged = (weights @ heads(V).float()).transpose(1, 2).contiguous().reshape(h.shape[0], h.shape[1], 320)
        return self.lowrank_B(self.lowrank_A(merged)), (tokens, K, V, weights)


class TaggedTrace:
    def __init__(self, destination, site):
        self.destination, self.site = destination, site
        self.ordinal = 0

    def append(self, value):
        self.destination.append(dict(value, site=self.site, site_ordinal=self.ordinal))
        self.ordinal += 1


class DualSiteCoordinator:
    """Non-module references: all actual tensors remain owned once by UNet."""
    def __init__(self, middle, last):
        self.middle, self.last = middle, last
        self.sites = {'middle': middle, 'last64': last}

    @property
    def mean(self):
        return self.middle.mean

    @property
    def group_rms(self):
        return self.middle.group_rms

    def normalized(self, E):
        return self.middle.normalized(E)

    def encode_E(self, E):
        return self.middle.encode_E(E)

    def encode_sites(self, E):
        return {site: branch.encode_E(E) for site, branch in self.sites.items()}

    @contextmanager
    def bind(self, E, *, enabled=True, trace=None):
        with ExitStack() as stack:
            for site, branch in self.sites.items():
                destination = TaggedTrace(trace, site) if trace is not None else None
                stack.enter_context(branch.bind(E, enabled=enabled, trace=destination))
            yield


def install(unet, normalization, *, seed=20261030):
    middle, named = install_middle(unet, normalization, seed=seed)
    # This call happens after the original eight tensors have their exact old
    # initialization. A separate CPU fork cannot consume their RNG stream.
    block = unet.get_submodule(LAST_PATH)
    need(not hasattr(block, 'e_dualsite_last_branch'), 'Last64 E branch already installed')
    last = LastEBranch(block, middle, seed=seed).to(block.norm2.weight.device)
    block.add_module('e_dualsite_last_branch', last)
    named = {**named, **{'e_last.'+name: p for name, p in last.named_parameters()}}
    need(len(named) == 10 and len({id(p) for p in named.values()}) == 10
         and sum(p.numel() for p in named.values()) == PARAMETERS, 'Exact shared-token 10-tensor scope required')
    return DualSiteCoordinator(middle, last), named
