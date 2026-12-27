"""Project-local LoRA/attention compatibility; never edits the upstream source."""
from contextlib import contextmanager
import math,types
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class LoRALinear(nn.Module):
    def __init__(self,base,rank=4,alpha=4.,generator=None):
        super().__init__()
        if not isinstance(base,nn.Linear) or not 1<=rank<=min(base.in_features,base.out_features):
            raise ValueError('LoRA expects a Linear and a valid rank')
        self.base=base.requires_grad_(False);self.rank=int(rank);self.alpha=float(alpha);self.enabled=True
        if not math.isfinite(self.alpha) or self.alpha<=0:raise ValueError('Positive finite LoRA alpha required')
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device='cpu',dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5),generator=generator)
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,dtype=torch.float32))
        self.A.data=self.A.data.to(base.weight.device);self.B.data=self.B.data.to(base.weight.device)
    def forward(self,x):
        y=self.base(x)
        if not self.enabled:return y
        # Master adapter weights stay FP32, even when the frozen UNet is FP16/BF16.
        with torch.autocast(device_type=x.device.type,enabled=False):
            d=F.linear(F.linear(x.float(),self.A),self.B)*(self.alpha/self.rank)
        return y+d.to(y.dtype)


def inject(unet,rank=4,alpha=4.,seed=20261026):
    generator=torch.Generator(device='cpu').manual_seed(seed);changed=[]
    for prefix,module in list(unet.named_modules()):
        if type(module).__name__ not in ('CrossAttention','MemoryEfficientCrossAttention'):continue
        for child in ('to_q','to_k','to_v','to_out.0'):
            owner=module.to_out if child=='to_out.0' else module;name='0' if child=='to_out.0' else child
            original=getattr(owner,name)
            if not isinstance(original,nn.Linear):raise ValueError('Unexpected attention projection '+prefix+'.'+child)
            setattr(owner,name,LoRALinear(original,rank,alpha,generator));changed.append(prefix+'.'+child)
    if not changed:raise ValueError('No official attention projections found')
    return changed


def adapters(model):return {n:m for n,m in model.named_modules() if isinstance(m,LoRALinear)}
def trainable(model):
    result={}
    for n,m in adapters(model).items():result[n+'.A']=m.A;result[n+'.B']=m.B
    actual={n for n,p in model.named_parameters() if p.requires_grad}
    if actual!=set(result):raise RuntimeError('Trainable whitelist differs: '+str(sorted(actual^set(result))))
    return result
@contextmanager
def enabled(model,value):
    items=list(adapters(model).values());old=[m.enabled for m in items]
    try:
        for m in items:m.enabled=bool(value)
        yield
    finally:
        for m,x in zip(items,old):m.enabled=x


def _attention(self,x,context=None,mask=None):
    context=x if context is None else context
    q=self.to_q(x);k=self.to_k(context);v=self.to_v(context);b,n,d=q.shape;h=self.heads
    q=q.reshape(b,n,h,d//h).transpose(1,2);k=k.reshape(b,-1,h,d//h).transpose(1,2);v=v.reshape(b,-1,h,d//h).transpose(1,2)
    keep=None if mask is None else mask.reshape(b,1,1,-1).bool()
    z=F.scaled_dot_product_attention(q,k,v,attn_mask=keep,dropout_p=0.,is_causal=False)
    return self.to_out(z.transpose(1,2).reshape(b,n,d))
def _transformer(self,x,context=None):
    if torch.is_grad_enabled():return checkpoint(self._forward,x,context,use_reentrant=False,preserve_rng_state=True)
    return self._forward(x,context)
def _resblock(self,x,emb):
    if torch.is_grad_enabled():return checkpoint(self._forward,x,emb,use_reentrant=False,preserve_rng_state=True)
    return self._forward(x,emb)
def _vae_attention(self,x):
    h=self.norm(x);q=self.q(h);k=self.k(h);v=self.v(h);b,c,height,width=q.shape
    def tokens(t):return t.reshape(b,c,height*width).transpose(1,2).unsqueeze(1)
    out=F.scaled_dot_product_attention(tokens(q),tokens(k),tokens(v),dropout_p=0.,is_causal=False)
    return x+self.proj_out(out.squeeze(1).transpose(1,2).reshape(b,c,height,width))
def _vae_checkpointed(self,*args):
    # Individual blocks release internal high-resolution activations. A single
    # checkpoint around the full decoder would still recreate its entire peak.
    if torch.is_grad_enabled():
        return checkpoint(self._diffusion_sft_original_forward,*args,use_reentrant=False,preserve_rng_state=True)
    return self._diffusion_sft_original_forward(*args)

def apply_compatibility(unet,vae):
    audit=dict(unet_sdpa=0,nonreentrant_transformer_checkpoint=0,nonreentrant_resblock_checkpoint=0,vae_sdpa=0,vae_decoder_resnet_checkpoints=0,vae_decoder_upsample_checkpoints=0,vae_decoder_attention_checkpoints=0,upstream_files_modified=False)
    for m in unet.modules():
        name=type(m).__name__
        if name in ('CrossAttention','MemoryEfficientCrossAttention'):
            m.forward=types.MethodType(_attention,m);audit['unet_sdpa']+=1
        elif name=='BasicTransformerBlock':
            m.forward=types.MethodType(_transformer,m);audit['nonreentrant_transformer_checkpoint']+=1
        elif name=='ResBlock':
            m.forward=types.MethodType(_resblock,m);audit['nonreentrant_resblock_checkpoint']+=1
    for m in vae.modules():
        if type(m).__name__=='AttnBlock':m.forward=types.MethodType(_vae_attention,m);audit['vae_sdpa']+=1
    decoder=getattr(vae,'decoder',vae)
    kinds={'ResnetBlock':'vae_decoder_resnet_checkpoints','Upsample':'vae_decoder_upsample_checkpoints','AttnBlock':'vae_decoder_attention_checkpoints'}
    for m in decoder.modules():
        kind=kinds.get(type(m).__name__)
        if kind is not None:
            if hasattr(m,'_diffusion_sft_original_forward'):raise RuntimeError('VAE checkpoint compatibility already applied')
            m._diffusion_sft_original_forward=m.forward
            m.forward=types.MethodType(_vae_checkpointed,m);audit[kind]+=1
    return audit
