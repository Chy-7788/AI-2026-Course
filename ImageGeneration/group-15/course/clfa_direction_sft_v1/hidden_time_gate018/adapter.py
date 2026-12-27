"""Keep original spatial R(E); add zero-initialized local hidden/time gates.

No original E/G0/shared/head/LoRA parameters are replaced or initialized here.
Twelve new FP32 tensors contain8644 parameters and are created with zeros only.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from course.clfa_direction_sft_v1.lp_spatial_condition006 import adapter as original

SITES=original.SITES
GATE_PARAMETERS=8644
JOINT_PARAMETERS=original.JOINT_PARAMETERS+GATE_PARAMETERS
JOINT_TENSORS=278
need=original.need


class LocalHiddenTimeGate(nn.Module):
    def __init__(self,channels,device):
        super().__init__()
        self.hidden_weight=nn.Parameter(torch.zeros((1,channels,1,1),device=device,dtype=torch.float32))
        self.time_weight=nn.Parameter(torch.zeros((1,1280),device=device,dtype=torch.float32))
        self.time_bias=nn.Parameter(torch.zeros((1,),device=device,dtype=torch.float32))

    def forward(self,native,embedding):
        need(native.ndim==4 and embedding.shape==(native.shape[0],1280)
             and native.device==embedding.device==self.hidden_weight.device,
             'Explicit actual native feature and1280 time embedding on one device required')
        with torch.autocast(device_type=native.device.type,enabled=False):
            local=F.conv2d(native.float(),self.hidden_weight)
            time=F.linear(embedding.float(),self.time_weight,self.time_bias)[:,:,None,None]
            gate=local+time
        need(gate.shape==(native.shape[0],1,*native.shape[2:]) and bool(gate.isfinite().all()),
             'Finite single-channel local hidden/time gate required')
        return gate


class GatedSpatialAdapter(nn.Module):
    def __init__(self,existing):
        super().__init__()
        # Retain the exact original Parameter objects/names, not copied weights.
        self.shared=existing.shared
        self.heads=existing.heads
        self.gates=nn.ModuleDict({str(s):LocalHiddenTimeGate(c,self.shared.weight.device) for s,_,c in SITES})
        need(sum(p.numel() for p in self.gates.parameters())==GATE_PARAMETERS
             and len(list(self.gates.parameters()))==12,'Exactly12 new tensors/8644 parameters')
        need(all(int(p.detach().count_nonzero())==0 for p in self.gates.parameters()),'Only zero gate initialization')
        self.eval()

    def validate_maps(self,maps):
        return original.SpatialConditionAdapter.validate_maps(self,maps)

    def residual(self,condition,scale,native,embedding,trace_entry=None):
        # This is the exact old R(E), including its original native dtype cast.
        old_residual=original.SpatialConditionAdapter.residual(self,condition,scale,native)
        gate=self.gates[str(scale)](native,embedding)
        with torch.autocast(device_type=native.device.type,enabled=False):
            residual=old_residual.float()*(1.+gate)
        residual=residual.to(dtype=native.dtype)
        need(bool(residual.isfinite().all()),'Finite modulated residual required')
        if trace_entry is not None:
            trace_entry.update(hidden_time_gate018=True,gate_uses_actual_native=True,
                gate_uses_actual_time_embedding=True,gate_shape=list(gate.shape),
                actual_time_embedding_shape=list(embedding.shape),
                actual_time_embedding_sha256=original.tensor_sha256(embedding),
                actual_gate_min=float(gate.detach().min()),
                actual_gate_max=float(gate.detach().max()),
                actual_gate_RMS=float(gate.detach().double().square().mean().sqrt()),
                actual_gate_max_abs=float(gate.detach().abs().max()))
        return residual


class GatedEncoderSpatialRoute(original.EncoderSpatialRoute):
    def _make_forward(self,original_forward,scale,condition,flags,trace):
        receipt=None
        if trace is not None:
            receipt=dict(site=f'input_blocks.{dict((s,i) for s,i,_ in SITES)[scale]}',
                actual_captured_map_sha256=original.tensor_sha256(condition),
                actual_captured_map_row_sha256=[original.tensor_sha256(row[None]) for row in condition],
                actual_map_rows_identical=all(torch.equal(row,condition[0]) for row in condition),
                native_lora_enabled_all=all(flags),native_projection_count=len(flags))

        def explicit(hidden,embedding,context,condition_tensor):
            self._check_native_flags(flags)
            entry=None
            if trace is not None:
                entry=dict(scale=scale,input_shape=list(hidden.shape),map_shape=list(condition_tensor.shape),
                    explicit_checkpoint_map=True,explicit_checkpoint_time_embedding=True,**receipt)
                trace.append(entry)
            native=original_forward(hidden,embedding,context)
            if entry is not None:entry['native_shape']=list(native.shape)
            residual=self.adapter.residual(condition_tensor,scale,native,embedding,entry)
            return original.ExactResidualAdd.apply(native,residual)

        def forward(hidden,embedding,context=None):
            need(hidden.shape[0]==condition.shape[0] and embedding.shape==(hidden.shape[0],1280),
                 'Explicit captured map/time-embedding batch match required')
            if torch.is_grad_enabled():
                return checkpoint(explicit,hidden,embedding,context,condition,
                    use_reentrant=False,preserve_rng_state=True)
            return explicit(hidden,embedding,context,condition)
        return forward


def assert_trainable_scope(unet,named):
    gates={n:p for n,p in named.items() if n.startswith('spatial.gates.')}
    old={n:p for n,p in named.items() if not n.startswith('spatial.gates.')}
    spatial={n:p for n,p in old.items() if n.startswith('spatial.')}
    lora={n:p for n,p in old.items() if n.startswith('lora_native.')}
    need(len(old)==266 and len(spatial)==10 and len(lora)==256
         and sum(p.numel() for p in old.values())==original.JOINT_PARAMETERS,
         'Exact original266/958240 scope must remain')
    expected={}
    for s,_,c in SITES:
        expected[f'spatial.gates.{s}.hidden_weight']=(1,c,1,1)
        expected[f'spatial.gates.{s}.time_weight']=(1,1280)
        expected[f'spatial.gates.{s}.time_bias']=(1,)
    need(set(gates)==set(expected) and all(tuple(gates[n].shape)==shape for n,shape in expected.items())
         and sum(p.numel() for p in gates.values())==GATE_PARAMETERS
         and len(named)==JOINT_TENSORS and sum(p.numel() for p in named.values())==JOINT_PARAMETERS,
         'Exactly original266 plus12 gate tensors/8644 parameters required')
    need(len({id(p) for p in named.values()})==JOINT_TENSORS
         and {id(p) for p in unet.parameters() if p.requires_grad}=={id(p) for p in named.values()},
         'Whole UNet trainable whitelist must equal278 unique G-owned tensors')


def gradient_summary(named,all_gradients):
    values=all_gradients['per_tensor']
    gate={n:v for n,v in values.items() if n.startswith('spatial.gates.')}
    old_spatial={n:v for n,v in values.items() if n.startswith('spatial.') and not n.startswith('spatial.gates.')}
    need(len(gate)==12 and all(math.isfinite(v) for v in gate.values()),'All12 actual gate gradients must be finite')
    return dict(per_tensor=gate,norm=math.sqrt(sum(v*v for v in gate.values())),
        nonzero_tensors=sum(v>0 for v in gate.values()),
        original_spatial_norm=math.sqrt(sum(v*v for v in old_spatial.values())))
