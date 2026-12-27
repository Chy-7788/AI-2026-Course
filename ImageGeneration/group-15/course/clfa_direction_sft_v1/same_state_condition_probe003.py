"""Finite same-state E interchange diagnostic; default inspection is CPU-only.

No optimizer, decoder, image sampling, feature extraction or VAE encoding.
An explicit root-only execution makes exactly 18 original UNet predictions.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new
from . import branch_probe001 as branch

NAMESPACE = ROOT / 'outputs/course/clfa_direction_sft_v1'
PLAN_SCHEMA = 'LP66_same_state_condition_probe003_plan_v1'
TERMINAL_SCHEMA = 'LP66_same_state_condition_probe003_terminal_v1'
TIMESTEPS = (400, 700, 950)
CONTROLS = ('correct_E', 'swapped_E', 'raw_G0')
CACHE_MANIFEST = dict(path=str(NAMESPACE/'native_protocol_LP66_finite_SFT001/prepared_cache_manifest.json'),
    sha256='2b6078dbb079c65cb1374178cd6a6f6d8dc90846cbbdf03129fe50c56616d5ea')


def checked_cache(plan):
    import torch
    from .runtime import tensor_sha
    metadata = read_bound(plan['prepared_cache_manifest'])
    branch.checked(metadata['cache'])
    payload = torch.load(metadata['cache']['path'], map_location='cpu', weights_only=True)
    require(payload['trial_plan'] == read_bound(plan['training_plan']), 'Original cached training plan changed')
    result = []
    for row in plan['records']:
        entries = [x for x in payload['cached'] if x['candidate_id'] == row['candidate_id']]
        require(len(entries) == 1, 'Exactly one existing selected TRAIN cache entry required')
        entry = entries[0]; receipt = row['prepared_cache_record']
        require(entry['sample_id'] == row['sample_id'] and entry['motion_only'] == row['frozen_E']
            and entry['B_context_receipt'] == receipt['B_context'], 'Cached selected roles changed')
        for name, shape, key in (('teacher_latent', (1,4,64,64), 'teacher_latent_sha256'),
                ('E63', (1,63), 'E63_sha256'), ('B_concat', (1,5,64,64), 'B_concat_sha256')):
            value = entry[name]
            require(value.device.type == 'cpu' and value.dtype == torch.float32
                and tuple(value.shape) == shape and bool(value.isfinite().all())
                and tensor_sha(value) == receipt[key], 'Finite unchanged selected cached tensor required: '+name)
        result.append(entry)
    require(len(result) == 2 and torch.equal(result[0]['B_concat'], result[1]['B_concat'])
        and not torch.equal(result[0]['E63'], result[1]['E63'])
        and not torch.equal(result[0]['teacher_latent'], result[1]['teacher_latent']),
        'Distinct E/teacher targets and one identical B context required')
    return result


def expected_plan():
    previous = branch.expected_plan()
    metadata = read_bound(CACHE_MANIFEST)
    terminal = read_bound(previous['training_terminal'])
    require(terminal['prepared_cache_manifest'] == CACHE_MANIFEST, 'Bind actual original training cache')
    records = []
    for old in previous['records']:
        row = dict(old)
        candidates = [r for r in metadata['records'] if r['candidate_id'] == row['candidate_id']]
        require(len(candidates) == 1 and candidates[0]['sample_id'] == row['sample_id'], 'Exact TRAIN cache membership required')
        row['prepared_cache_record'] = candidates[0]
        require(candidates[0]['motion_only'] == row['frozen_E']
            and candidates[0]['E63_sha256'] == row['expected_E_sha256'], 'No new or reordered E allowed')
        records.append(row)
    result = dict(schema=PLAN_SCHEMA, frozen=True, training_plan=previous['training_plan'],
        training_terminal=previous['training_terminal'], checkpoint=previous['checkpoint'],
        checkpoint_trainable_hashes=previous['checkpoint_trainable_hashes'],
        normalizer=previous['normalizer'], old_code=previous['old_code'],
        prepared_cache_manifest=CACHE_MANIFEST, prepared_cache=branch.checked(metadata['cache']),
        records=records, source_order=list(branch.FIXED_IDS), timesteps=list(TIMESTEPS), controls=list(CONTROLS),
        code={str(Path(__file__).relative_to(ROOT)).replace('\\','/'):binding(__file__),
            'course/clfa_direction_sft_v1/branch_probe001.py':binding(ROOT/'course/clfa_direction_sft_v1/branch_probe001.py')},
        noise='private CPU FP32 normal seed SHA256(same_state_probe003|t); same noise across both teacher origins at each t',
        state='z_t=a*z_origin+s*epsilon, a=sqrt(alpha_bar[t]), s=sqrt(1-alpha_bar[t])',
        delta='global sign: predicted z003-z005=-(s/a)*(epsilon(E003)-epsilon(E005)) at the SAME z_t,t,B',
        budget=dict(UNet_predictions=18, backward_calls=0, optimizer_updates=0, new_images=0,
            sampling_steps=0, E_extractions=0, teacher_VAE_encodings=0, B_VAE_encodings=0),
        observation='original attention called once; read-only lowrank_A input prehook observes merged; no extra neural forward',
        limits=['Two known TRAIN examples, one B, final joint checkpoint; not generalization or unique historical training causality.',
            'Teacher latent difference includes motion, translation, interpolation and other appearance changes.',
            'High-noise epsilon condition differences are small in a/s; record exact alpha and x0 conversion.',
            'R/h compares residual to norm2 query, not actual native residual strength.',
            'Output-space anchor/epsilon gradient conflict is not parameter-space gradient conflict.',
            'No naturalness or motion success can be inferred from this non-generative diagnostic.'],
        val_or_test_used=False, automatic_followup=False, quality_improvement_claimed=False)
    checked_cache(result)
    return result


def validate_plan(reference):
    result=read_bound(branch.checked(reference))
    require(result == expected_plan(), 'Frozen same-state source/input/budget plan changed')
    return result


def tensor_stats(value, spatial_dim=1):
    """Read-only energy statistics. Zero-energy fractions remain explicit NA."""
    value=value.detach().double()
    energy=float(value.square().mean())
    mean=value.mean(dim=spatial_dim,keepdim=True)
    return dict(RMS=math.sqrt(energy), spatial_mean_energy_fraction=(float(mean.square().mean())/energy if energy else None),
        spatial_variation_RMS=float((value-mean).square().mean().sqrt()))


class AttentionObserver:
    def __init__(self,runtime):
        self.runtime=runtime; self.current=None; self.rows=[]; self.restorations=[]; self.handles=[]

    @contextmanager
    def install(self):
        saved=[]
        try:
            for site,component in self.runtime.e_branch.sites.items():
                previous=component.attention
                own='attention' in component.__dict__; old_own=component.__dict__.get('attention')
                captured=[]
                def before_A(module,args,*,captured=captured):
                    require(self.current is not None and len(args)==1, 'Observed merged must belong to one current prediction')
                    captured.append(tensor_stats(args[0]))
                self.handles.append(component.lowrank_A.register_forward_pre_hook(before_A))
                def observe(h,E,*,site=site,original=previous,captured=captured):
                    require(self.current is not None and not captured, 'One unconsumed observation at a time')
                    returned=original(h,E)
                    require(len(captured)==1, 'Exactly one actual lowrank_A input required; no replay')
                    residual,(_,K,V,weights)=returned
                    from .runtime import tensor_sha
                    w=weights.detach().double()
                    require(w.shape[-1]==6 and bool(w.isfinite().all())
                        and bool(residual.isfinite().all()), 'Finite original six-token attention required')
                    entropy=float((-(w*w.clamp_min(1e-300).log()).sum(-1)).mean()/math.log(6))
                    R=tensor_stats(residual); H=tensor_stats(h)
                    self.rows.append(dict(**self.current,site=site,E_sha256=tensor_sha(E),
                        normalized_attention_entropy=entropy,
                        attention_weights=tensor_stats(weights,spatial_dim=2),
                        V_across_tokens=tensor_stats(V,spatial_dim=1),
                        actual_merged=captured.pop(),actual_residual=R,normalized_query=H,
                        residual_over_query_RMS=(R['RMS']/H['RMS'] if H['RMS'] else None),
                        original_attention_calls=1,extra_attention_calls=0,returned_original_tuple_unmodified=True))
                    return returned
                component.attention=observe
                saved.append((site,component,previous,own,old_own))
            yield self
        finally:
            for handle in self.handles: handle.remove()
            self.handles.clear()
            for site,component,previous,own,old_own in reversed(saved):
                if own: component.attention=old_own
                else: delattr(component,'attention')
                exact=branch.callable_identity(component.attention)==branch.callable_identity(previous)
                self.restorations.append(dict(site=site,attention_callable_restored=exact))
                require(exact,'Restore original attention callable')
            self.current=None


def vector_comparison(predicted,target):
    p=predicted.detach().double(); target=target.detach().double()
    pe=float(p.square().mean());te=float(target.square().mean());error=float((p-target).square().mean())
    return dict(predicted_RMS=math.sqrt(pe),target_RMS=math.sqrt(te),MSE=error,
        norm_ratio=(math.sqrt(pe/te) if te else None),
        cosine=(float((p*target).mean())/math.sqrt(pe*te) if pe and te else None),
        gain_over_zero_delta=(1-error/te if te else None))


def summarize_predictions(predictions,noise,z003,z005,a,s,origin_index):
    """All epsilon predictions share exactly one z_t,t,B; global delta sign is 003 minus 005."""
    p=predictions; correct=p['correct_E'];wrong=p['swapped_E'];raw=p['raw_G0']
    mse=lambda x,y:float((x.detach().double()-y.detach().double()).square().mean())
    e003,e005=(correct,wrong) if origin_index==0 else (wrong,correct)
    predicted_delta=-(s/a)*(e003-e005)
    target_delta=z003-z005
    common=(correct+wrong)*.5-raw; differential=(e003-e005)*.5
    from .runtime import tensor_sha
    gradient_scale=2/correct.numel()
    g_eps=gradient_scale*(correct-noise).double();g_anchor=.1*gradient_scale*(correct-raw).double()
    result=dict(correct_epsilon_MSE=mse(correct,noise),swapped_epsilon_MSE=mse(wrong,noise),
        raw_G0_epsilon_MSE=mse(raw,noise),correct_anchor_MSE=mse(correct,raw),
        swapped_anchor_MSE=mse(wrong,raw),correct_vs_swapped_advantage=mse(wrong,noise)-mse(correct,noise),
        global_delta003_minus005=vector_comparison(predicted_delta,target_delta),
        epsilon_common_minus_raw=tensor_stats(common.flatten(2).transpose(1,2)),
        epsilon_half_condition_difference=tensor_stats(differential.flatten(2).transpose(1,2)),
        output_space_epsilon_anchor_gradient=vector_comparison(g_anchor,g_eps),
        prediction_sha256={k:tensor_sha(v) for k,v in p.items()},
        precise_scope='Fixed-state conditional denoising evidence; not decoded motion, naturalness, or parameter-gradient causality.')
    return result


def noise_for_t(timestep):
    import torch
    seed=int.from_bytes(hashlib.sha256(f'same_state_probe003|{timestep}'.encode()).digest()[:8],'big')&0x7fffffffffffffff
    return torch.randn((1,4,64,64),generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.float32),seed


def execute(plan_ref,out):
    plan=validate_plan(plan_ref)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True','Root-only original GPU0 environment required')
    out=Path(out).resolve();require(out.parent==NAMESPACE.resolve(),'Exclusive direct new output namespace required')
    out.mkdir(exist_ok=False)
    slots=[dict(candidate_id=r['candidate_id'],timestep=t,control=c,status='unattempted',actual_UNet_predictions=0)
        for r in plan['records'] for t in TIMESTEPS for c in CONTROLS]
    report=dict(schema=TERMINAL_SCHEMA,plan=plan_ref,producer_pid=os.getpid(),completed=False,
        started_utc=datetime.now(timezone.utc).isoformat(),records=slots,comparisons=[],
        actual_UNet_predictions=0,backward_calls=0,optimizer_created=False,optimizer_updates=0,
        new_images=0,sampling_steps=0,E_extractions=0,teacher_VAE_encodings=0,B_VAE_encodings=0,
        val_or_test_used=False,quality_improvement_claimed=False,models_loaded=False)
    save_new(out/'execution_plan.json',dict(report));runtime=None;observer=None;started=time.monotonic();saved_predictions=[]
    try:
        from .runtime import Runtime,tensor_sha
        from . import training
        entries=checked_cache(plan);old_plan=read_bound(plan['training_plan'])
        runtime=Runtime.__new__(Runtime);runtime.memory=runtime.clip_module=runtime.forward_hook=None
        Runtime.__init__(runtime,out/'runtime',old_plan['assets'],load_farl=False)
        report['models_loaded']=True;torch=runtime.torch
        named=training.install_trainables(runtime,plan['normalizer'])
        training.reload_checkpoint(runtime,named,plan['checkpoint'],plan['training_plan'])
        expected=plan['checkpoint_trainable_hashes']
        require({n:tensor_sha(p) for n,p in named.items()}==expected,'Loaded exact final266 tensors required')
        require(runtime.unet_calls==0,'No hidden preparation/replay UNet calls')
        require(torch.equal(runtime.e_branch.mean.cpu(),torch.tensor(plan['normalizer']['mean_fp32'],dtype=torch.float32))
            and torch.equal(runtime.e_branch.group_rms.cpu(),torch.tensor(plan['normalizer']['group_rms_fp32'],dtype=torch.float32)),
            'Exact original frozen normalizer buffers required')
        wrappers=branch.inventory(runtime,named);original_flags={n:w.enabled for n,w in wrappers.items()}
        report['before_native_LoRA_flags']=original_flags
        observer=AttentionObserver(runtime)
        with observer.install(),torch.no_grad():
            for index,entry in enumerate(entries):
                for timestep in TIMESTEPS:
                    with runtime.guard.work('same_state_'+entry['candidate_id']+'_t'+str(timestep)):
                        noise_cpu,noise_seed=noise_for_t(timestep);noise=noise_cpu.to(runtime.empty.device)
                        t=torch.tensor([timestep],device=runtime.empty.device,dtype=torch.long)
                        state=runtime.model.q_sample(entry['teacher_latent'].to(runtime.empty.device),t,noise=noise).detach()
                        alpha=float(runtime.model.alphas_cumprod[timestep]);a=math.sqrt(alpha);s=math.sqrt(1-alpha)
                        require(0<a<1 and 0<s<1,'Internal finite conversion coefficients required')
                        outputs={};calls_before=runtime.unet_calls
                        for control in CONTROLS:
                            slot=next(r for r in slots if r['candidate_id']==entry['candidate_id'] and r['timestep']==timestep and r['control']==control)
                            E=entries[1-index]['E63'] if control=='swapped_E' else entry['E63']
                            slot.update(status='attempted',state_sha256=tensor_sha(state),noise_sha256=tensor_sha(noise),
                                E_sha256=tensor_sha(E),B_concat_sha256=tensor_sha(entry['B_concat']),noise_seed=noise_seed,
                                alpha_bar=alpha,a=a,s=s)
                            before=runtime.unet_calls;before_observations=len(observer.rows)
                            observer.current=dict(candidate_id=entry['candidate_id'],timestep=timestep,control=control)
                            try:
                                output=training.predict(runtime,entry,state,t,weights_on=control!='raw_G0',E_override=E)
                                require(bool(output.isfinite().all()) and output.shape==state.shape and not output.requires_grad,'Finite no-grad original epsilon prediction required')
                                require(len(observer.rows)-before_observations==(0 if control=='raw_G0' else 2),'Exactly two actual attention observations per conditional prediction')
                                require(runtime.last_prediction_audit['E_sha256']==tensor_sha(E)
                                    and runtime.last_prediction_audit['B_concat_sha256']==slot['B_concat_sha256'],'Actual E/B route must match fixed state role')
                                slot.update(status='predicted',prediction_sha256=tensor_sha(output),actual_prediction_audit=runtime.last_prediction_audit)
                                outputs[control]=output.detach().cpu()
                            except BaseException as error:
                                slot.update(status='failed',error=type(error).__name__+': '+str(error));raise
                            finally:
                                slot['actual_UNet_predictions']=runtime.unet_calls-before
                                report['actual_UNet_predictions']=runtime.unet_calls
                                observer.current=None
                            require(slot['actual_UNet_predictions']==1,'One and only one original UNet prediction per slot')
                    require(runtime.unet_calls-calls_before==3,'Exact three conditions on one state')
                    report['comparisons'].append(dict(candidate_id=entry['candidate_id'],timestep=timestep,
                        alpha_bar=alpha,a=a,s=s,**summarize_predictions(outputs,noise_cpu,entries[0]['teacher_latent'],entries[1]['teacher_latent'],a,s,index)))
                    saved_predictions.append(dict(candidate_id=entry['candidate_id'],timestep=timestep,
                        state=state.cpu(),noise=noise_cpu,predictions=outputs))
                    print(json.dumps(dict(candidate_id=entry['candidate_id'],timestep=timestep,actual_UNet_predictions=runtime.unet_calls)),flush=True)
        require(runtime.unet_calls==18 and len(observer.rows)==24,'Exactly18 UNet/24 actual E attention observations')
        runtime.check_frozen()
        require({n:tensor_sha(p) for n,p in named.items()}==expected
            and all(p.grad is None for p in runtime.model.parameters())
            and {n:w.enabled for n,w in wrappers.items()}==original_flags,'Unchanged266/base/no-grad/restored flags required')
        report.update(completed=all(r['status']=='predicted' for r in slots),final266_hashes_exact=True,
            frozen_base_E_parser=True,all_gradients_None=True,native_LoRA_flags_restored=True)
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        if observer is not None:
            report['attention_observations']=observer.rows;report['attention_restoration']=observer.restorations
        if runtime is not None:
            if hasattr(runtime,'unet_calls'):report['actual_UNet_predictions']=runtime.unet_calls
            try:runtime.close()
            except BaseException as error:report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error))
        if saved_predictions:
            try:
                import torch
                torch.save(dict(plan=plan_ref,records=saved_predictions),out/'actual_predictions.pt')
                report['actual_predictions']=binding(out/'actual_predictions.pt')
            except BaseException as error:
                report.update(completed=False,prediction_artifact_error=type(error).__name__+': '+str(error),
                    prediction_artifact_traceback=traceback.format_exc())
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            predicted_slots=sum(r['status']=='predicted' for r in slots),failed_slots=sum(r['status']=='failed' for r in slots),
            unattempted_slots=sum(r['status']=='unattempted' for r in slots))
        save_new(out/'terminal_report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.execute:
        require(args.freeze_plan is None and args.plan is not None and args.plan_sha and args.out,'Explicit bound frozen plan/output required')
        report=execute(dict(path=str(args.plan.absolute()),sha256=args.plan_sha),args.out)
        print(json.dumps(dict(completed=report['completed'],actual_UNet_predictions=report['actual_UNet_predictions'])),flush=True)
        return 0 if report['completed'] else 1
    plan=expected_plan()
    if args.freeze_plan:
        out=args.freeze_plan.absolute();require(out.parent==NAMESPACE.absolute(),'Direct new frozen plan namespace required')
        out.mkdir(exist_ok=False);save_new(out/'plan.json',plan)
        print(json.dumps(binding(out/'plan.json')),flush=True)
    else:
        print(json.dumps(dict(schema=PLAN_SCHEMA,CPU_inspection=True,models_loaded=False,GPU_used=False,
            source_order=plan['source_order'],budget=plan['budget'],actual_updates=0)),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
