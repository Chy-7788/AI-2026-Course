"""Prepare a finite two-fixed-state paired x0 attainability experiment.

Fresh original G0; fixed007 qB@400/950; same frozen E/maps/B/teachers.
Default only inspects metadata/file bytes. Root separately reviews/freezes and
launches. No sampler, new noise, E/VAE forward, images, VAL, or automatic queue.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from course.clfa_direction_sft_v1 import fullG_component_state_probe015 as fixed

ROOT=fixed.ROOT
NS=fixed.NS
IDS=fixed.IDS
TIMESTEPS=fixed.TIMESTEPS
SCHEMA='shared_qB_pair_main016_plan_v1'
TERMINAL='shared_qB_pair_main016_terminal_v1'
CHECKPOINT='shared_qB_pair_main016_checkpoint_v1'
SOURCE='course/clfa_direction_sft_v1/shared_qB_pair_main016.py'
PROBE015=dict(path=str(NS/'LP66_fullG_components015_run001/terminal_report.json'),
    sha256='18bc5f8abfaa1ddcc944e17e88141750bb37a97b0dfd073ae03f02c92aa598d2')
RECIPE=dict(seed=20261030,joint_updates=128,per_timestep_updates=64,exposures_per_E=128,
    spatial_learning_rate=1e-3,LoRA_learning_rate=1e-4,betas=[.9,.999],eps=1e-8,
    weight_decay=0.,gradient_clip_norm=1.,anchor_coefficient=.1,normalization_c=1.,
    loss='mean_E(global_x0_MSE_to_teacher + .1*global_x0_MSE_to_same_raw_G0)',
    corruption='Only saved007 qB@400/950; no q_sample or experimental noise draws',
    spatial_weight='Uniform global MSE, no ROI',min_SNR_cap=False,
    backward_policy='E003 loss/2 backward, E005 loss/2 backward, one joint clip/AdamW',
    fresh_G0=True,failed_parent_loaded=False,original_G0_E_architecture_and_sampling_unchanged=True)
BUDGET=dict(initial950_UNet=3,training_UNet=384,final_fixed_UNet=6,total_UNet=393,
    joint_updates=128,backward_calls=256,per_E_exposures=128,per_timestep_updates=64,
    initial400_zero_reuses_first_training_three_predictions=True,
    optimizer_objects=1,new_noise_draws=0,E_extractions=0,VAE_encodes=0,VAE_decodes=0,
    sampling_steps=0,images=0,VAL=0,test=0)
GATE=dict(per_timestep_delta_opt_cosine_min=.5,per_timestep_delta_opt_norm_ratio_min=.5,
    per_timestep_delta_opt_norm_ratio_max=1.5,per_teacher_MSE_to_initial_raw_max=.5,
    correct_teacher_must_beat_other_teacher=True,missing_or_zero_denominator_is_not_pass=True,
    local_fixed_state_numeric_gate_only=True,semantic_or_naturalness_or_generalization_gate=False)

need=fixed.need
binding=fixed.binding
checked=fixed.checked
read=fixed.read
local=fixed.local
save_new=fixed.save_new


def expected_plan(*,frozen=False):
    context=fixed.expected_plan(frozen=False)
    diagnosis=read(PROBE015)
    need(diagnosis['schema']==fixed.TERMINAL and diagnosis['completed'] is True
         and diagnosis['actual_UNet']==36 and diagnosis['small_spatial_adapter_forwards']==96
         and diagnosis['updates']==diagnosis['backwards']==0
         and all(diagnosis.get(k) is True for k in ('frozen_exact','common_checkpoint_unchanged',
             'trainables_flags_callables_restored','all_gradients_None'))
         and len(diagnosis['state_summaries'])==6
         and all(r['old007_raw_replay']['exact'] is True for r in diagnosis['state_summaries']),
         'Only genuine completed015 and exact raw replay support this fixed-input design')
    code=dict(context['code']);code[SOURCE]=binding(__file__)
    for ref in code.values():checked(ref)
    schedule=[dict(joint_update=i+1,timestep=TIMESTEPS[i%2],candidate_order=list(IDS)) for i in range(128)]
    return dict(schema=SCHEMA,frozen=frozen,source=binding(__file__),code=code,diagnostic015=PROBE015,
        original010_metadata_reference=context['training_plan'],source_plan=context['source_plan'],
        assets_plan=context['assets_plan'],B_record=context['B_record'],conditions=context['conditions'],
        fixed_plan=context['fixed_plan'],fixed_terminal=context['fixed_terminal'],fixed_tensors=context['fixed_tensors'],
        target_latent_sha256=context['target_latent_sha256'],state_sha256={str(t):context['state_sha256'][str(t)]['qB'] for t in TIMESTEPS},
        noise_sha256=context['noise_sha256'],frozen_base_fingerprint=context['frozen_base_fingerprint'],
        recipe=RECIPE,budget=BUDGET,numeric_gate=GATE,schedule=schedule,
        teacher_epsilon='(saved_state-a*teacher_latent_j)/s; shared qB noise is not the teacher target',
        x0='(saved_state-s*epsilon_prediction)/a',
        unconstrained_objective_optimum='(teacher_j+.1*raw_x0)/1.1; delta_opt=(teacher003-teacher005)/1.1',
        c_is_fixed_one=True,prediction_self_normalization=False,ROI=False,min_SNR_cap=False,
        high_noise_amplification_is_retained=True,fresh_G0=True,failed_parent_loaded=False,
        automatic_execution=False,automatic_evaluation=False,automatic_append_steps=False,
        full_sampling_or_semantic_success_claimed=False,test_or_val_used=False,
        setup_initialization='Existing fixed Runtime/adapter setup uses its private initialization; no experimental noise is drawn',
        limits=[
            'Only two saved qB states/two known TRAIN actions/one B are fitted; not all46 sampling states.',
            'This changes supervision recipe, corruption, joint update, and spatial weighting; not a one-factor causal experiment.',
            'At950 s/a is about10.966; epsilon-gradient quadratic time factor is about120, not removed or capped.',
            'Passing the numeric gate is not semantic motion, naturalness, privacy, or generalization success.',
            'Failure does not by itself identify model capacity or a unique optimization cause.',
            'No new image, VAL, data expansion, restart or append-steps is authorized by completion.'])


def scope(runtime,named):
    return dict(lora_flags=tuple(m.enabled for m in runtime.spatial_route.native_lora.values()),
        forwards={s:('forward' in b.__dict__,b.__dict__.get('forward')) for s,b in runtime.spatial_route.sites.items()},
        requires_grad={n:p.requires_grad for n,p in named.items()},bound=runtime.spatial_route._bound,sampling=runtime.sampling)


def vector_stats(predicted,target):
    return fixed.vector_stats(predicted,target)


def summarize(initial,final,latents):
    measurements={};gate_rows=[]
    for t in TIMESTEPS:
        key=str(t);start=initial[key];end=final[key]
        raw=start['x0']['raw'];pred=end['x0'];opt={cid:(latents[cid]+.1*raw)/1.1 for cid in IDS}
        rows={}
        for cid in IDS:
            other=IDS[1] if cid==IDS[0] else IDS[0]
            mse=lambda x,y:float((x.double()-y.double()).square().mean())
            initial_error=mse(raw,latents[cid]);matched=mse(pred[cid],latents[cid]);wrong=mse(pred[cid],latents[other])
            ratio=matched/initial_error if initial_error else None
            rows[cid]=dict(teacher_MSE=matched,opt_MSE=mse(pred[cid],opt[cid]),wrong_teacher_MSE=wrong,
                initial_raw_teacher_MSE=initial_error,teacher_MSE_to_initial_raw_ratio=ratio,
                teacher_half_error_pass=ratio is not None and ratio<=.5,correct_vs_wrong_pass=matched<wrong)
        delta=pred[IDS[0]]-pred[IDS[1]];teacher_delta=latents[IDS[0]]-latents[IDS[1]];opt_delta=teacher_delta/1.1
        against_opt=vector_stats(delta,opt_delta);against_teacher=vector_stats(delta,teacher_delta)
        cosine=against_opt['cosine'];ratio=against_opt['norm_ratio']
        delta_pass=cosine is not None and ratio is not None and cosine>=.5 and .5<=ratio<=1.5
        raw_exact=bool(start['epsilon']['raw'].equal(end['epsilon']['raw']))
        passed=raw_exact and delta_pass and all(r['teacher_half_error_pass'] and r['correct_vs_wrong_pass'] for r in rows.values())
        measurements[key]=dict(per_teacher=rows,conditional_delta_vs_teacher=against_teacher,
            conditional_delta_vs_opt=against_opt,delta_numeric_pass=delta_pass,numeric_gate_passed=passed,
            initial_raw_exact_final_raw=raw_exact)
        gate_rows.append(passed)
    return dict(per_timestep=measurements,numeric_gate_passed=all(gate_rows),
        scope='Two known fixed-state numeric attainability only; no image/semantic/generalization conclusion')


def execute(plan_ref,output,root_authorized_source_sha):
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
         and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
         'Root-only original GPU0/ResourceGuard environment required')
    plan=read(plan_ref);need(plan==expected_plan(frozen=True),'Frozen016 source/input/recipe/budget changed')
    need(root_authorized_source_sha==binding(__file__)['sha256'],'Root must authorize exact reviewed016 source')
    out=local(output);need(out.parent==NS.resolve() and not out.exists(),'Exclusive direct output required');out.mkdir()
    report=dict(schema=TERMINAL,plan=plan_ref,source=plan['source'],completed=False,pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(),updates=0,backwards=0,backward_attempts=0,
        actual_UNet=0,optimizer_created=False,E_extractions=0,VAE_encodes=0,VAE_decodes=0,
        new_noise_draws=0,images=0,sampling_steps=0,fresh_G0=True,failed_parent_loaded=False,
        test_or_val_used=False,automatic_followup=False,prediction_records=[],training_slots=[dict(r,status='unattempted') for r in plan['schedule']],
        zero_gates={},clipped_updates=0,maximum_preclip_norm=0.,
        per_timestep={str(t):dict(updates=0,clipped_updates=0,maximum_preclip_norm=0.) for t in TIMESTEPS},
        per_E_exposures={cid:0 for cid in IDS},numeric_gate_passed=None)
    save_new(out/'execution_plan.json',dict(report))
    payload=dict(schema='shared_qB_pair_main016_actual_tensors_v1',plan=plan_ref,
        fixed_inputs={},initial_measurements={},final_measurements={},training_steps=[])
    runtime=None;named={};torch=None;before=None;initial_hashes=None;initial_scope=None;hooks=[]
    rng_cpu=None;rng_cuda=None;optimizer=None;started=time.monotonic();current_step=None
    try:
        import torch as torch_module
        torch=torch_module
        from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime
        from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
        from course.clfa_direction_sft_v1 import branch_probe001 as branch
        from course.clfa_direction_sft_v1 import training as helpers
        from course.clfa_direction_sft_v1.runtime import tensor_sha
        old=torch.load(checked(plan['fixed_tensors']),map_location='cpu',weights_only=True)
        need(old['schema']=='spatial006_state_diagnostic007_actual_tensors_v1'
             and fixed.same_ref(old['plan'],plan['fixed_plan']),'Exact saved007 payload')
        latents=old['target_latents']
        need({cid:tensor_sha(v) for cid,v in latents.items()}==plan['target_latent_sha256'],'Exact teacher latents')
        runtime=Runtime(out/'runtime',read(plan['assets_plan'])['assets'])
        named=runtime.install_trainables(seed=20261030)
        initial_hashes=experiment.hashes(named);initial_scope=scope(runtime,named)
        with runtime.guard.work('paired016_frozen_before',gpu_compute=False):before=helpers.fingerprint(runtime,named)
        need(before==plan['frozen_base_fingerprint'],'Same original frozen base')
        prepared=branch.load_B(runtime,plan['B_record']);source=read(plan['source_plan'])
        need(tensor_sha(prepared['B_concat'])==old['B_concat_sha256']
             and torch.equal(prepared['B_latent'],old['B_latent'])
             and tensor_sha(runtime.empty)==plan['B_record']['expected_pair_trace']['empty_text_sha256'],
             'Exactly original native B/text context')
        entries=experiment.load_motion_maps(source)
        map_hashes={e['candidate_id']:e['map_tensor_hashes'] for e in entries}
        need(map_hashes==old['map_hashes'],'Exactly original trained maps')
        maps={e['candidate_id']:{s:v.to(runtime.empty.device).detach() for s,v in e['maps'].items()} for e in entries}
        targets={cid:z.to(runtime.empty.device).detach() for cid,z in latents.items()}
        states={};times={};coeff={}
        for t in TIMESTEPS:
            key=str(t);g=old['timesteps'][key];saved=g['origins']['qB'];state=saved['state']
            need(tensor_sha(state)==plan['state_sha256'][key] and tensor_sha(g['noise'])==plan['noise_sha256'][key]
                 and all(torch.equal(saved['teacher_epsilon_targets'][cid],(state-g['a']*latents[cid])/g['s']) for cid in IDS)
                 and torch.equal(g['a'],runtime.model.sqrt_alphas_cumprod[t].detach().cpu())
                 and torch.equal(g['s'],runtime.model.sqrt_one_minus_alphas_cumprod[t].detach().cpu()),
                 'Saved qB state/noise/teacher labels/native coefficients exact')
            states[key]=state.to(runtime.empty.device).detach();times[key]=torch.tensor([t],device=runtime.empty.device,dtype=torch.long)
            coeff[key]=(g['a'].to(runtime.empty.device),g['s'].to(runtime.empty.device))
            payload['fixed_inputs'][key]=dict(state=state,noise=g['noise'],a=g['a'],s=g['s'],alpha_bar=g['alpha_bar'],
                teacher_epsilon_targets=saved['teacher_epsilon_targets'])
        payload.update(target_latents=latents,map_hashes=map_hashes,B_concat_sha256=old['B_concat_sha256'])
        report.update(frozen_before=before,initial_trainable_hashes=initial_hashes,actual_map_hashes=map_hashes,
            B_concat_sha256=tensor_sha(prepared['B_concat']),empty_text_sha256=tensor_sha(runtime.empty),
            coefficient_factors={k:dict(s_over_a=float(s/a),epsilon_quadratic_time_factor=float((s/a).square())) for k,(a,s) in coeff.items()})

        def forbid_vae(kind):
            def forbid(module,args):report[kind]+=1;raise ValueError('016 forbids VAE forward')
            return forbid
        hooks.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        hooks.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        rng_cpu=torch.get_rng_state().clone();rng_cuda=torch.cuda.get_rng_state(0).clone()

        def x0(key,epsilon):
            a,s=coeff[key]
            value=(states[key]-s*epsilon)/a
            need(bool(value.isfinite().all()),'Finite fixed-state x0 estimate required')
            return value

        def predict(key,cid,phase,step=None,holder=None):
            slot=dict(phase=phase,joint_update=step,timestep=int(key),arm='raw' if cid is None else cid,
                      status='attempted',actual_UNet=0)
            report['prediction_records'].append(slot);calls=runtime.unet_calls
            runtime.last_prediction_audit=None
            try:
                with runtime.guard.work(f'paired016_{phase}_{step}_{key}_{cid}'):
                    value=runtime.predict(prepared,None if cid is None else maps[cid],states[key],times[key],weights_on=cid is not None)
                if holder is not None:holder['epsilon']['raw' if cid is None else cid]=value.detach().cpu().clone()
                need(runtime.unet_calls-calls==1 and bool(value.isfinite().all()),'Exactly one finite explicit prediction')
                slot.update(status='completed',prediction_sha256=tensor_sha(value),audit=runtime.last_prediction_audit)
                return value
            except BaseException as error:
                slot.update(status='failed',error=type(error).__name__+': '+str(error),audit=runtime.last_prediction_audit)
                raise
            finally:slot['actual_UNet']=runtime.unet_calls-calls

        def measure(key,phase,require_zero=False):
            holder=dict(epsilon={},x0={});payload[phase][key]=holder
            with torch.no_grad():
                for cid in (None,*IDS):
                    value=predict(key,cid,phase,holder=holder)
                    holder['x0']['raw' if cid is None else cid]=x0(key,value).detach().cpu().clone()
            if require_zero:
                need(all(torch.equal(holder['epsilon'][cid],holder['epsilon']['raw']) for cid in IDS),
                     'Both fresh E predictions must exactly equal raw before training')
                report['zero_gates'][key]=True
            return holder

        # Three extra950 calls precede every optimizer update. The400 zero gate
        # is measured by the first training triple, with no intervening step.
        measure('950','initial_measurements',require_zero=True)
        optimizer=torch.optim.AdamW([
            dict(params=[p for n,p in named.items() if n.startswith('spatial.')],lr=1e-3),
            dict(params=[p for n,p in named.items() if n.startswith('lora_native.')],lr=1e-4)],
            betas=(.9,.999),eps=1e-8,weight_decay=0.)
        optimizer.zero_grad(set_to_none=True);report['optimizer_created']=True
        for scheduled,step_slot in zip(plan['schedule'],report['training_slots']):
            update=scheduled['joint_update'];key=str(scheduled['timestep']);step_slot['status']='attempted'
            current_step=dict(joint_update=update,timestep=int(key),epsilon={},x0={},losses={},status='attempted')
            payload['training_steps'].append(current_step)
            with torch.no_grad():raw=predict(key,None,'train',update,current_step).detach();raw_x0=x0(key,raw).detach()
            current_step['x0']['raw']=raw_x0.cpu().clone()
            if key in payload['initial_measurements']:
                need(torch.equal(current_step['epsilon']['raw'],payload['initial_measurements'][key]['epsilon']['raw']),
                     'Raw G0 anchor must remain exact on the same fixed state')
            if update==1:
                need(key=='400' and report['updates']==0,'First400 update and prior950 zero gate required')
                payload['initial_measurements']['400']=dict(epsilon={'raw':current_step['epsilon']['raw']},
                    x0={'raw':current_step['x0']['raw']})
            for cid in IDS:
                predicted=predict(key,cid,'train',update,current_step)
                predicted_x0=x0(key,predicted)
                current_step['x0'][cid]=predicted_x0.detach().cpu().clone()
                if update==1:
                    need(torch.equal(predicted,raw) and report['updates']==0,
                         'Each400 E zero gate must precede firstAdamW; backward changes no parameter')
                    payload['initial_measurements']['400']['epsilon'][cid]=current_step['epsilon'][cid]
                    payload['initial_measurements']['400']['x0'][cid]=current_step['x0'][cid]
                with runtime.guard.work(f'paired016_backward_{update}_{cid}'):
                    teacher_loss=(predicted_x0-targets[cid]).square().mean()
                    anchor_loss=(predicted_x0-raw_x0).square().mean()
                    loss=.5*(teacher_loss+.1*anchor_loss)
                    need(bool(loss.isfinite()) and loss.requires_grad,'Finite connected global paired x0 loss required')
                    report['backward_attempts']+=1;loss.backward();report['backwards']+=1
                    gradients=experiment.gradients(named)
                current_step['losses'][cid]=dict(teacher_MSE=float(teacher_loss.detach()),
                    raw_anchor_MSE=float(anchor_loss.detach()),scaled_joint_contribution=float(loss.detach()),
                    accumulated_gradients_after_this_backward=gradients)
                report['per_E_exposures'][cid]+=1
                del predicted,predicted_x0,teacher_loss,anchor_loss,loss
            if update==1:
                need(set(payload['initial_measurements']['400']['epsilon'])=={'raw',*IDS}
                     and report['zero_gates']['950'] is True and report['updates']==0,
                     'Both states/all E zero checks before firstAdamW')
                need(gradients['spatial_norm']>0 and gradients['LoRA_norm']>0,
                     'Both G parameter groups require finite nonzero first combined gradient')
                report.update(first_gradient_gate_passed=True,first_combined_gradients=gradients)
                report['zero_gates']['400']=True
            with runtime.guard.work('paired016_joint_clip_AdamW_'+str(update)):
                norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.))
                need(math.isfinite(norm),'Finite combined preclip gradient norm required')
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            report['updates']+=1;report['clipped_updates']+=int(norm>1.)
            report['maximum_preclip_norm']=max(report['maximum_preclip_norm'],norm)
            bucket=report['per_timestep'][key];bucket['updates']+=1;bucket['clipped_updates']+=int(norm>1.)
            bucket['maximum_preclip_norm']=max(bucket['maximum_preclip_norm'],norm)
            need(scope(runtime,named)==initial_scope,'Flags/callables/trainable scope changed after joint update')
            step_slot.update(status='completed',preclip_norm=norm)
            current_step.update(status='completed',preclip_norm=norm,optimizer_update=report['updates'])
            log=dict(joint_update=update,timestep=int(key),losses=current_step['losses'],preclip_norm=norm,
                actual_UNet=runtime.unet_calls,backwards=report['backwards'],updates=report['updates'])
            with (out/'training.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(log,allow_nan=False)+'\n')
            print(json.dumps(dict(joint_update=update,timestep=int(key),preclip_norm=norm,
                teacher_MSE={cid:current_step['losses'][cid]['teacher_MSE'] for cid in IDS})),flush=True)
        need(report['updates']==128 and report['backwards']==report['backward_attempts']==256
             and runtime.unet_calls==387 and all(v['updates']==64 for v in report['per_timestep'].values())
             and report['per_E_exposures']=={cid:128 for cid in IDS},'Exact128joint/256back/384train+3initial budget')
        final_hashes=experiment.hashes(named)
        for t in TIMESTEPS:measure(str(t),'final_measurements')
        need(runtime.unet_calls==393 and experiment.hashes(named)==final_hashes,'Six final fixed predictions only; weights unchanged')
        results=summarize(payload['initial_measurements'],payload['final_measurements'],latents)
        payload['numerical_measurements']=results
        report.update(numerical_measurements=results,numeric_gate_passed=results['numeric_gate_passed'],
            final_trainable_hashes=final_hashes,changed_spatial_tensors=sum(initial_hashes[n]!=h for n,h in final_hashes.items() if n.startswith('spatial.')),
            changed_LoRA_tensors=sum(initial_hashes[n]!=h for n,h in final_hashes.items() if n.startswith('lora_native.')))
        need(report['VAE_encodes']==report['VAE_decodes']==0 and scope(runtime,named)==initial_scope,
             'No VAE and exact original scope required')
        need(torch.equal(rng_cpu,torch.get_rng_state()) and torch.equal(rng_cuda,torch.cuda.get_rng_state(0)),
             'Training on saved states must not consume post-setup RNG')
        final_path=out/'final.pt'
        torch.save(dict(schema=CHECKPOINT,plan=plan_ref,updates=128,backwards=256,
            trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
            clean_G0=True,failed_parent=False,numeric_gate_passed=results['numeric_gate_passed'],
            semantic_success_claimed=False,automatic_resume_allowed=False),final_path)
        final_ref=binding(final_path)
        save_new(str(final_path)+'.json',dict(checkpoint=final_ref,plan=plan_ref,updates=128,backwards=256,
            trainable_hashes=final_hashes,numeric_gate_passed=results['numeric_gate_passed'],semantic_success_claimed=False))
        report.update(final_checkpoint=final_ref,completed=True,RNG_unchanged=True)
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for slot in report['training_slots']:
            if slot['status']=='attempted':slot.update(status='failed',error=report['error'])
        if current_step is not None and current_step['status']=='attempted':current_step.update(status='failed',error=report['error'])
    finally:
        for handle in reversed(hooks):handle.remove()
        report['VAE_forbidden_hooks_removed']=True
        if runtime is not None:
            report['actual_UNet']=runtime.unet_calls
            try:
                if named:
                    # Preserve unexpected pending gradients before clearing for closure.
                    pending={n:p.grad.detach().cpu().clone() for n,p in named.items() if p.grad is not None}
                    if pending:payload['pending_gradients_at_termination']=pending
                    for p in named.values():p.grad=None
                experiment.frozen(runtime,named)
                need(initial_scope is not None and scope(runtime,named)==initial_scope,'Training scopes/callables/flags did not restore')
                with runtime.guard.work('paired016_frozen_after',gpu_compute=False):after=helpers.fingerprint(runtime,named)
                need(before==after==plan['frozen_base_fingerprint'],'Original frozen base changed')
                need(all(p.grad is None for p in runtime.model.parameters()),'No gradients retained after closure')
                for ref in plan['code'].values():checked(ref)
                for ref in (plan['fixed_tensors'],plan['B_record']['prepared_B_conditioning'],*[r['condition'] for r in plan['conditions']]):checked(ref)
                need(rng_cpu is not None and torch.equal(rng_cpu,torch.get_rng_state())
                     and torch.equal(rng_cuda,torch.cuda.get_rng_state(0)),'Post-setup RNG changed')
                report.update(frozen_after=after,frozen_exact=True,cleanup_frozen=True,all_gradients_None=True,
                    flags_callables_restored=True,files_unchanged=True,RNG_unchanged=True,
                    terminal_trainable_hashes=experiment.hashes(named))
                if report.get('final_trainable_hashes') is not None:
                    need(report['terminal_trainable_hashes']==report['final_trainable_hashes'],'Post-measure final266 changed')
            except BaseException as error:
                report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error),cleanup_traceback=traceback.format_exc())
            try:runtime.close();report['runtime_closed']=True
            except BaseException as error:report.update(completed=False,runtime_close_error=type(error).__name__+': '+str(error))
        if torch is not None:
            try:
                archive=out/'actual_tensors.pt';torch.save(payload,archive)
                report.update(actual_tensors=binding(archive),partial_tensors_retained=not report['completed'])
                if not report['completed'] and named:
                    partial=out/'partial_trainable_state_NOT_RESUMABLE.pt'
                    torch.save(dict(plan=plan_ref,updates=report['updates'],resumable=False,
                        trainable_state={n:p.detach().cpu().clone() for n,p in named.items()}),partial)
                    report['partial_trainable_state']=binding(partial)
            except BaseException as error:report.update(completed=False,artifact_error=type(error).__name__+': '+str(error))
        records=report['prediction_records']
        report.update(completed_predictions=sum(r['status']=='completed' for r in records),
            failed_predictions=sum(r['status']=='failed' for r in records),
            attempted_predictions=len(records),unattempted_predictions=max(0,393-len(records)),
            forward_spatial_site_entries=sum(r.get('audit',{}).get('forward_spatial_site_trace_count',0) for r in records if r.get('audit')),
            checkpoint_replay_spatial_site_entries=sum(max(0,len(r['audit'].get('spatial_site_traces',[]))
                -r['audit'].get('forward_spatial_site_trace_count',0)) for r in records if r.get('audit')),
            completed_joint_updates=sum(r['status']=='completed' for r in report['training_slots']),
            failed_joint_updates=sum(r['status']=='failed' for r in report['training_slots']),
            unattempted_joint_updates=sum(r['status']=='unattempted' for r in report['training_slots']),
            finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',report)
    return report,binding(out/'terminal_report.json')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--out',type=Path)
    parser.add_argument('--root-authorized-source-sha')
    args=parser.parse_args();need(not(args.execute and args.freeze_plan),'Preparation and execution are separate')
    if args.execute:
        need(args.plan and args.plan_sha and args.out and args.root_authorized_source_sha,'Explicit reviewed plan/source/output required')
        report,ref=execute(dict(path=str(args.plan),sha256=args.plan_sha),args.out,args.root_authorized_source_sha)
        print(json.dumps(dict(completed=report['completed'],terminal=ref,actual_UNet=report['actual_UNet'],updates=report['updates'])))
        return 0 if report['completed'] else 1
    preview=expected_plan(frozen=False);need('torch' not in sys.modules,'Default must remain metadata-only')
    result=dict(prepared_only=True,source=preview['source'],budget=BUDGET,plan_preview=preview,
        torch_imported=False,models_loaded=False,GPU_used=False,formal_plan_frozen=False,automatic_execution=False)
    if args.freeze_plan:
        out=local(args.freeze_plan);need(out.parent==NS.resolve() and not out.exists(),'Exclusive direct plan namespace')
        out.mkdir();save_new(out/'plan.json',expected_plan(frozen=True))
        result=dict(prepared_only=True,plan=binding(out/'plan.json'),source=preview['source'],budget=BUDGET,
            torch_imported=False,models_loaded=False,GPU_used=False,formal_plan_frozen=True,automatic_execution=False)
    print(json.dumps(result,ensure_ascii=True,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
