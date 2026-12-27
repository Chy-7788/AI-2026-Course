"""Install unchanged E sites first, then wrap original native attention only."""
from __future__ import annotations
from .e_dualsite_branch import install as install_E
from .common import require

E_PARAMETERS=160768
LORA_PARAMETERS=829952
JOINT_PARAMETERS=990720


def install(unet,normalization,*,seed=20261030):
    from course.diffusion_sft_v1.lora import inject,adapters
    E,named_E=install_E(unet,normalization,seed=seed)
    original={name:module for name,module in unet.named_modules()
        if type(module).__name__ in ('CrossAttention','MemoryEfficientCrossAttention')}
    projections=inject(unet,rank=4,alpha=4.,seed=seed)
    wrapped=adapters(unet)
    require(set(wrapped)==set(projections),'Native attention wrapper inventory differs')
    named_L={f'lora_native.{name}.{part}':getattr(module,part)
        for name,module in wrapped.items() for part in ('A','B')}
    named={**named_E,**named_L}
    require(len({id(p) for p in named.values()})==len(named),'Joint tensors must be registered exactly once')
    require({id(p) for p in unet.parameters() if p.requires_grad}=={id(p) for p in named.values()},
        'Trainable tensors escape exact E/native-LoRA union')
    for branch in E.sites.values():
        require(branch._attn in original.values()
            and all(type(getattr(branch._attn,'to_'+part)).__name__=='LoRALinear' for part in ('q','k','v')),
            'Both E sites must call the same live native LoRA QKV wrappers')
    E.native_lora=wrapped
    E.joint_installation=dict(E_first=True,native_attention_count=len(original),native_projection_count=len(projections),
        E_tensor_count=len(named_E),LoRA_tensor_count=len(named_L),
        E_parameter_count=sum(p.numel() for p in named_E.values()),
        LoRA_parameter_count=sum(p.numel() for p in named_L.values()),
        E_QKV_go_through_native_LoRA=True,original_files_modified=False)
    return E,named


def parameter_groups(named):
    E=[p for n,p in named.items() if n.startswith(('e_side.','e_last.'))]
    L=[p for n,p in named.items() if n.startswith('lora_native.')]
    require(len(E)==10 and len(L)==256 and len(named)==266
        and sum(p.numel() for p in E)==E_PARAMETERS and sum(p.numel() for p in L)==LORA_PARAMETERS,
        'Actual original G0 requires exact10+256 tensors /160768+829952 parameters')
    return [dict(params=E,lr=1e-3,group_name='continuous_E'),
            dict(params=L,lr=5e-5,group_name='native_attention_LoRA')]
