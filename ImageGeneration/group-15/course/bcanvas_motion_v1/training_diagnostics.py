"""Read-only real-UNet motion-branch diagnostics and CPU-only LR estimates.

Hooks observe existing forwards without replacing outputs. The optional AdamW
calculation changes only an unregistered CPU adapter clone, never G or a saved
checkpoint. Initial same-state swap-E equality is expected for a zero branch.
"""
from contextlib import contextmanager
import json


def rms(value):
    return float(value.detach().double().square().mean().sqrt().cpu())


@contextmanager
def capture_time_embedding(runtime):
    """Return per-forward base/actual-residual RMS, without adding a forward."""
    module=runtime.model.model.diffusion_model.time_embed
    pending=[];rows=[]
    def before(_module,_inputs,output):
        pending.append(output.detach().clone())
    def after(_module,_inputs,output):
        if not pending:raise RuntimeError('Time-embedding hook order differs')
        base=pending.pop(0)
        residual=output.detach()-base
        denominator=rms(base)
        rows.append(dict(base_time_embed_RMS=denominator,actual_added_residual_RMS=rms(residual),
            actual_time_embed_after_RMS=rms(output),
            residual_to_base_RMS_ratio=rms(residual)/max(denominator,1e-30),
            shape=list(output.shape),finite=bool(output.detach().isfinite().all()),
            outputs_changed_by_observer=False))
    # Adapter's actual hook was installed first. Observe before and after it.
    first=module.register_forward_hook(before,prepend=True)
    last=module.register_forward_hook(after)
    try:yield rows
    finally:
        first.remove();last.remove()
        if pending:raise RuntimeError('Unpaired time-embedding diagnostic hook')


def gradient_and_LR_estimates(runtime,named,e63,alternate_e63,base_time_embed_rms,
                              motion_lrs=(1e-4,5e-4,1e-3),lora_lr=5e-5):
    """Describe measured gradients; estimate first AdamW step on a CPU clone.

    This is a single-probe analytic estimate, not an effective-batch update or
    forecast of convergence. AdamW moments are assumed initially zero, wd=0,
    bias correction enabled, and global norm clipping at1.
    """
    import torch
    from .conditioning import MotionTimeAdapter
    if not named or any(p.grad is None or not bool(p.grad.isfinite().all()) for p in named.values()):
        raise ValueError('Actual finite measured gradients for both groups required')
    groups={}
    total_norm=sum(float(p.grad.detach().double().square().sum().cpu()) for p in named.values())**.5
    clip_factor=min(1.,1./max(total_norm,1e-30))
    for group,prefix in [('lora','lora.'),('motion_adapter','motion_adapter.')]:
        values=[p for name,p in named.items() if name.startswith(prefix)]
        groups[group]=dict(tensor_count=len(values),parameter_RMS_by_tensor=[rms(p) for p in values],
            actual_gradient_RMS_by_tensor=[rms(p.grad) for p in values],
            gradient_L2=sum(float(p.grad.detach().double().square().sum().cpu()) for p in values)**.5)
    original={name:value.detach().cpu().clone() for name,value in runtime.motion_adapter.state_dict().items()}
    config=runtime.motion_adapter.configuration()
    A=e63.detach().cpu();other=alternate_e63.detach().cpu()
    estimates=[]
    for rate in motion_lrs:
        clone=MotionTimeAdapter(config['time_embed_dim'],hidden_dim=config['hidden_dim'],
            mean=config['mean'],scale=config['scale'],initialization_seed=config['initialization_seed']).eval()
        clone.load_state_dict(original,strict=True)
        with torch.no_grad():
            for name,p in clone.named_parameters():
                gradient=named['motion_adapter.'+name].grad.detach().cpu()*clip_factor
                p.add_(-float(rate)*gradient/(gradient.abs()+1e-8))
            delta=clone(A);other_delta=clone(other)
        estimates.append(dict(motion_learning_rate=float(rate),lora_learning_rate=float(lora_lr),
            estimated_motion_residual_RMS=rms(delta),
            estimated_motion_residual_to_actual_base_RMS_ratio=rms(delta)/max(float(base_time_embed_rms),1e-30),
            estimated_swap_E_residual_difference_RMS=rms(delta-other_delta),
            estimate_only=True,UNet_prediction_effect_measured=False,
            optimizer_created=False,G_weights_changed=False))
    return dict(measured_parameter_groups=groups,actual_total_gradient_L2=total_norm,
        analytic_global_clip_factor=clip_factor,analytic_first_step_candidates=estimates,
        assumptions='One real-probe gradient; zero AdamW moments/bias corrected/wd0/eps1e-8/clip1. Not the four-sample accumulated gradient.',
        actual_training_updates=0,quality_improvement_claimed=False,
        first_step_estimates_are_not_a_learning_rate_acceptance_rule=True)


def same_state_swap_E(runtime,cached,alternate_e63,state,timestep):
    """Root calls under ResourceGuard; no optimizer, target replacement or RNG."""
    from .train import predict
    torch=runtime.torch
    alternate={**cached,'E63':alternate_e63.detach().cpu()}
    with runtime.guard.work('real_UNet_same_B_state_swap_A_E_diagnostic'),torch.no_grad():
        original=predict(runtime,cached,state,timestep,lora_on=True,motion_on=True)
        changed=predict(runtime,alternate,state,timestep,lora_on=True,motion_on=True)
    return dict(prediction_difference_RMS=rms(original-changed),
        original_prediction_RMS=rms(original),changed_prediction_RMS=rms(changed),
        predictions_exactly_equal=bool(torch.equal(original,changed)),
        E_vectors_exactly_equal=bool(torch.equal(cached['E63'].detach().cpu(),alternate_e63.detach().cpu())),
        noisy_state_timestep_B_concat_emptytext_held_fixed=True,
        zero_initialization_expected_prediction_difference=0.,
        this_measures_condition_effect_not_action_correctness=True,
        optimizer_created=False,actual_training_updates=0)


if __name__=='__main__':
    print(json.dumps(dict(mode='inspect_only',models_loaded=False,GPU_used=False,
        metrics=['actual pre/post UNet time_embed RMS','actual added motion residual RMS and ratio',
                 'same B/state/t swap A E prediction RMS difference','per-group parameter/gradient RMS',
                 'CPU-only analytic first AdamW motion LR scale estimates'],
        E_swap_zero_start='Exact equality is expected before branch learning; check again after genuine positive-update checkpoint',
        decision='No automatic LR/epoch selection; root freezes one finite scope after real measurements',
        actual_training_updates=0,quality_improvement_claimed=False),ensure_ascii=False))
