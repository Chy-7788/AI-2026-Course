"""One controlled hidden/time gate addition to the exact016 fixed-state recipe.

CPU source preparation only by default. A frozen reviewed plan and separate root
manual launch are required. No new E/G0/teacher/state/noise/sampling/VAL protocol.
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

from course.clfa_direction_sft_v1 import shared_qB_pair_main016 as baseline
from course.clfa_direction_sft_v1 import fullG_component_state_probe015 as fixed

ROOT=fixed.ROOT
NS=fixed.NS
IDS=fixed.IDS
TIMESTEPS=fixed.TIMESTEPS
SCHEMA='hidden_time_gate018_plan_v1'
TERMINAL='hidden_time_gate018_terminal_v1'
CHECKPOINT='hidden_time_gate018_checkpoint_v1'
SOURCE='course/clfa_direction_sft_v1/hidden_time_gate018/trainer.py'
BASELINE016=dict(path=str(NS/'LP66_shared_qB_pair_main016_train001/terminal_report.json'),
    sha256='60eeb889b114e14a8f878182bc53ed46126867e1ba8a3c86a6df48b5a637854c')
DESIGN=dict(path=str(NS/'LP66_hidden_time_gate_candidate_PREPARED_ONLY001/design.md'),
    sha256='44e3c898a4d2a40c0d19d97ba0f9291a84aca869d34ad5e680fc7d84e5361a23')
GATE_SPEC=dict(original_tensors=266,original_parameters=958240,new_gate_tensors=12,new_gate_parameters=8644,
    joint_tensors=278,joint_parameters=966884,formula='h + R(E)*(1+g(h,time_embedding))',
    hidden_projection='four1x1 C->1 without bias',time_projection='four1280->1 with bias',
    initialization='all new parameters exactly zero; no RNG draw',
    original_shared_heads_and_LoRA_parameter_objects_and_initial_hashes_preserved=True,
    original_E_G0_weights_maps_teachers_and_sampling_unchanged=True,
    first_gate_gradient_is_zero_when_R_zero=True)
RECIPE=dict(baseline.RECIPE)
RECIPE.pop('original_G0_E_architecture_and_sampling_unchanged')
RECIPE.update(G_owned_hidden_time_gate_added=True,original_G0_E_weights_and_sampling_unchanged=True)
BUDGET=dict(baseline.BUDGET)
GATE=dict(baseline.GATE)
need=fixed.need
binding=fixed.binding
checked=fixed.checked
read=fixed.read
local=fixed.local
save_new=fixed.save_new
scope=baseline.scope
summarize=baseline.summarize


def expected_plan(*,frozen=False):
    context=baseline.expected_plan(frozen=False)
    actual=read(BASELINE016);checked(DESIGN)
    need(actual['schema']==baseline.TERMINAL and actual['completed'] is True
         and actual['actual_UNet']==393 and actual['updates']==128 and actual['backwards']==256
         and all(actual.get(k) is True for k in ('frozen_exact','cleanup_frozen','flags_callables_restored','all_gradients_None'))
         and len(actual['initial_trainable_hashes'])==266,
         'Actual completed016 is an initialization/data/recipe reference, never a parent checkpoint')
    code=dict(context['code'])
    for name in ('__init__.py','adapter.py','runtime.py','trainer.py'):
        path='course/clfa_direction_sft_v1/hidden_time_gate018/'+name
        code[path]=binding(path)
    for ref in code.values():checked(ref)
    plan=dict(context,schema=SCHEMA,frozen=frozen,source=binding(__file__),code=code,
        reference016_terminal=BASELINE016,gate_design=DESIGN,gate_spec=GATE_SPEC,
        expected_original_266_initial_hashes=actual['initial_trainable_hashes'],
        recipe=RECIPE,budget=BUDGET,numeric_gate=GATE,only_G_owned_interface_gate_changed_from016=True,
        original266_initialization_must_match_actual016=True,failed016_weights_loaded=False,
        gate_gradients_may_be_zero_at_first_update=True,subsequent_gate_gradients_and_changes_must_be_reported=True,
        fixed_state_is_diagnostic_only=True,full_two_action_sampling_requires_separate_root_launch=True,
        manual_two_image_diagnostic_planned_after_integrity_even_if_numeric_gate_false=True)
    plan['limits']=list(context['limits'])+[
        'One additional G-owned hidden/time gate is a controlled interface candidate, not proven capacity repair.',
        'Original266 initialization, fixed states, loss,128joint budget, LR and clip match016; no failed weights load.',
        'Fixed-state numbers are diagnostic only; root plans a separate manual two-image sampling experiment after intact finite completion, even if numeric gate is false.',
        'The two actual action images must be reviewed before any later expansion; numeric false remains false and image generation is not a reward for a numeric pass.',
        'Gate gradients are exactly zero initially when R=0; later nonzero gradients/changed parameters are evidence, not semantic success.']
    return plan


def validate_training(reference,checkpoint_ref,plan_ref,*,require_numeric_gate=False):
    value=read(reference);checked(checkpoint_ref);plan=read(plan_ref)
    need(value['schema']==TERMINAL and value['completed'] is True and value['plan']==plan_ref
         and plan['schema']==SCHEMA and plan['frozen'] is True and plan['gate_spec']==GATE_SPEC
         and value['updates']==128 and value['backwards']==value['backward_attempts']==256
         and value['actual_UNet']==393 and value['final_checkpoint']==checkpoint_ref
         and all(value.get(k) is True for k in ('frozen_exact','cleanup_frozen','flags_callables_restored','all_gradients_None'))
         and value['original_266_initial_hashes']==plan['expected_original_266_initial_hashes']
         and value['original_266_initialization_exact'] is True and value['initial_gate_all_zero'] is True
         and value['total_trainable_tensors']==278 and value['total_trainable_parameters']==966884
         and value['zero_gates']=={'950':True,'400':True}
         and len(value['final_trainable_hashes'])==278
         and not any(k in value for k in ('error','cleanup_error','artifact_error','runtime_close_error')),
         'Only genuine bounded018 final with original initialization and exact closure may load')
    need(not require_numeric_gate or value['numeric_gate_passed'] is True,
         'This caller explicitly required the unchanged fixed-state numeric gate')
    need(local(checkpoint_ref['path']).parent==local(reference['path']).parent
         and local(checkpoint_ref['path']).name=='final.pt','Final must belong to this actual018 run')
    return value


def load_checkpoint(runtime,named,reference,plan_ref,trained):
    from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    value=runtime.torch.load(checked(reference),map_location='cpu',weights_only=True)
    need(set(value)=={'schema','plan','updates','backwards','trainable_state','clean_G0','failed_parent',
        'numeric_gate_passed','semantic_success_claimed','automatic_resume_allowed','gate_spec'}
         and value['schema']==CHECKPOINT and value['plan']==plan_ref
         and value['updates']==128 and value['backwards']==256 and value['clean_G0'] is True
         and value['failed_parent'] is False and value['gate_spec']==GATE_SPEC
         and value['semantic_success_claimed'] is False and value['automatic_resume_allowed'] is False
         and value['numeric_gate_passed'] is trained['numeric_gate_passed']
         and set(value['trainable_state'])==set(named) and len(named)==278,
         'Exact018 final schema/278 names required')
    wanted={n:tensor_sha(v) for n,v in value['trainable_state'].items()}
    sidecar=read(binding(str(local(reference['path']))+'.json'))
    need(sidecar==dict(checkpoint=reference,plan=plan_ref,updates=128,backwards=256,
        trainable_hashes=wanted,numeric_gate_passed=value['numeric_gate_passed'],semantic_success_claimed=False,
        gate_spec=GATE_SPEC) and wanted==trained['final_trainable_hashes'],
        'Final278 hashes must match actual terminal and sidecar')
    with runtime.torch.no_grad():
        for n,p in named.items():
            v=value['trainable_state'][n]
            need(v.shape==p.shape and v.dtype==p.dtype and bool(v.isfinite().all()),'Exact finite018 tensor')
            p.copy_(v.to(p.device));p.grad=None
    need(experiment.hashes(named)==wanted,'Exact new-process018 final load failed')
    runtime.check_frozen()


def execute(plan_ref,output,root_authorized_source_sha):
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
         and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
         'Root-only original GPU0/ResourceGuard environment required')
    plan=read(plan_ref);need(plan==expected_plan(frozen=True),'Frozen018 source/input/recipe/budget changed')
    need(root_authorized_source_sha==binding(__file__)['sha256'],'Root must authorize exact reviewed018 source')
    out=local(output);need(out.parent==NS.resolve() and not out.exists(),'Exclusive direct output required');out.mkdir()
    report=dict(schema=TERMINAL,plan=plan_ref,source=plan['source'],completed=False,pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(),updates=0,backwards=0,backward_attempts=0,
        actual_UNet=0,optimizer_created=False,E_extractions=0,VAE_encodes=0,VAE_decodes=0,
        new_noise_draws=0,images=0,sampling_steps=0,fresh_G0=True,failed_parent_loaded=False,
        test_or_val_used=False,automatic_followup=False,prediction_records=[],training_slots=[dict(r,status='unattempted') for r in plan['schedule']],
        zero_gates={},clipped_updates=0,maximum_preclip_norm=0.,
        per_timestep={str(t):dict(updates=0,clipped_updates=0,maximum_preclip_norm=0.) for t in TIMESTEPS},
        per_E_exposures={cid:0 for cid in IDS},numeric_gate_passed=None,gate_spec=GATE_SPEC,
        gate_gradient_nonzero_observed=False,first_nonzero_gate_gradient_joint_update=None)
    save_new(out/'execution_plan.json',dict(report))
    payload=dict(schema='hidden_time_gate018_actual_tensors_v1',plan=plan_ref,
        fixed_inputs={},initial_measurements={},final_measurements={},training_steps=[])
    runtime=None;named={};torch=None;before=None;initial_hashes=None;initial_scope=None;hooks=[]
    rng_cpu=None;rng_cuda=None;optimizer=None;started=time.monotonic();current_step=None
    try:
        import torch as torch_module
        torch=torch_module
        from .runtime import Runtime
        from .adapter import assert_trainable_scope,gradient_summary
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
        named=runtime.install_trainables(seed=20261030,expected_original_hashes=plan['expected_original_266_initial_hashes'])
        initial_hashes=experiment.hashes(named);initial_scope=scope(runtime,named)
        original_hashes={n:h for n,h in initial_hashes.items() if not n.startswith('spatial.gates.')}
        initial_gate_hashes={n:h for n,h in initial_hashes.items() if n.startswith('spatial.gates.')}
        need(original_hashes==plan['expected_original_266_initial_hashes'] and len(initial_gate_hashes)==12
             and all(int(p.detach().count_nonzero())==0 for n,p in named.items() if n.startswith('spatial.gates.')),
             'Original266 init exact and new12 gate tensors all zero')
        report.update(original_266_initial_hashes=original_hashes,initial_gate_hashes=initial_gate_hashes,
            original_266_initialization_exact=True,initial_gate_all_zero=True,total_trainable_tensors=len(named),
            total_trainable_parameters=sum(p.numel() for p in named.values()))
        with runtime.guard.work('gate018_frozen_before',gpu_compute=False):before=helpers.fingerprint(runtime,named)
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
            def forbid(module,args):report[kind]+=1;raise ValueError('018 forbids VAE forward')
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
                with runtime.guard.work(f'gate018_{phase}_{step}_{key}_{cid}'):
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
                with runtime.guard.work(f'gate018_backward_{update}_{cid}'):
                    teacher_loss=(predicted_x0-targets[cid]).square().mean()
                    anchor_loss=(predicted_x0-raw_x0).square().mean()
                    loss=.5*(teacher_loss+.1*anchor_loss)
                    need(bool(loss.isfinite()) and loss.requires_grad,'Finite connected global paired x0 loss required')
                    report['backward_attempts']+=1;loss.backward();report['backwards']+=1
                    gradients=experiment.gradients(named)
                    gate_gradients=gradient_summary(named,gradients)
                if gate_gradients['nonzero_tensors']>0:
                    report['gate_gradient_nonzero_observed']=True
                    if report['first_nonzero_gate_gradient_joint_update'] is None:
                        report['first_nonzero_gate_gradient_joint_update']=update
                current_step['losses'][cid]=dict(teacher_MSE=float(teacher_loss.detach()),
                    raw_anchor_MSE=float(anchor_loss.detach()),scaled_joint_contribution=float(loss.detach()),
                    accumulated_gradients_after_this_backward=gradients,gate_gradients=gate_gradients,
                    gate_actual_forward_stats=[{k:row[k] for k in ('scale','actual_gate_min',
                        'actual_gate_max','actual_gate_RMS','actual_gate_max_abs')}
                        for row in runtime.last_prediction_audit['spatial_site_traces'][
                            :runtime.last_prediction_audit['forward_spatial_site_trace_count']]])
                report['per_E_exposures'][cid]+=1
                del predicted,predicted_x0,teacher_loss,anchor_loss,loss
            if update==1:
                need(set(payload['initial_measurements']['400']['epsilon'])=={'raw',*IDS}
                     and report['zero_gates']['950'] is True and report['updates']==0,
                     'Both states/all E zero checks before firstAdamW')
                need(gradients['spatial_norm']>0 and gradients['LoRA_norm']>0,
                     'Both G parameter groups require finite nonzero first combined gradient')
                need(gate_gradients['norm']==0.,'Fresh R=0 makes first-step gate gradients zero; do not demand nonzero')
                report.update(first_gradient_gate_passed=True,first_combined_gradients=gradients,
                    first_gate_gradients=gate_gradients,first_gate_gradient_zero_as_expected=True)
                report['zero_gates']['400']=True
            with runtime.guard.work('gate018_joint_clip_AdamW_'+str(update)):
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
            changed_original_spatial_tensors=sum(initial_hashes[n]!=h for n,h in final_hashes.items()
                if n.startswith('spatial.') and not n.startswith('spatial.gates.')),
            changed_gate_tensors=sum(initial_hashes[n]!=h for n,h in final_hashes.items() if n.startswith('spatial.gates.')),
            changed_LoRA_tensors=sum(initial_hashes[n]!=h for n,h in final_hashes.items() if n.startswith('lora_native.')))
        report['gate_gradient_and_parameter_change_observed']=bool(report['gate_gradient_nonzero_observed'] and report['changed_gate_tensors']>0)
        need(report['VAE_encodes']==report['VAE_decodes']==0 and scope(runtime,named)==initial_scope,
             'No VAE and exact original scope required')
        need(torch.equal(rng_cpu,torch.get_rng_state()) and torch.equal(rng_cuda,torch.cuda.get_rng_state(0)),
             'Training on saved states must not consume post-setup RNG')
        final_path=out/'final.pt'
        torch.save(dict(schema=CHECKPOINT,plan=plan_ref,updates=128,backwards=256,
            trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
            clean_G0=True,failed_parent=False,numeric_gate_passed=results['numeric_gate_passed'],
            semantic_success_claimed=False,automatic_resume_allowed=False,gate_spec=GATE_SPEC),final_path)
        final_ref=binding(final_path)
        save_new(str(final_path)+'.json',dict(checkpoint=final_ref,plan=plan_ref,updates=128,backwards=256,
            trainable_hashes=final_hashes,numeric_gate_passed=results['numeric_gate_passed'],semantic_success_claimed=False,
            gate_spec=GATE_SPEC))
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
                runtime.check_frozen();assert_trainable_scope(runtime.model.model.diffusion_model,named)
                need(initial_scope is not None and scope(runtime,named)==initial_scope,'Training scopes/callables/flags did not restore')
                with runtime.guard.work('gate018_frozen_after',gpu_compute=False):after=helpers.fingerprint(runtime,named)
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
                    need(report['terminal_trainable_hashes']==report['final_trainable_hashes'],'Post-measure final278 changed')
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
