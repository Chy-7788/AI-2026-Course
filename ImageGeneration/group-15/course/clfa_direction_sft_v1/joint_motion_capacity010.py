"""One shared-checkpoint, same-B two-motion training pilot.

Fresh original G0, original frozen spatial E/maps, unchanged weighted009 G and
optimizer/loss. Alternating TRAIN003/005 gives256 exposures per condition in
512 acc1 updates. Each pair deliberately shares the original008 t/noise draw:
256 unique Gaussian draws, not512 IID noise draws. One final checkpoint only.
TRAIN003 uses uniform full-latent supervision for its whole-head pose;
TRAIN005 retains its exact009 coarse lower-face weighting. Both per-record
weights are normalized to mean1 and apply identically to epsilon/.1 anchor.
The coarse005 box is not applied to003 and is not a generic ROI method.
Preparation is CPU only; no queue or automatic model execution is provided.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new
from course.clfa_direction_sft_v1 import mouth_weighted_capacity009 as weighted009

NS=ROOT/'outputs/course/clfa_direction_sft_v1'
CIDS=('LP32_003','LP32_005')
SCHEMA='joint_motion_capacity010_plan_v1'
TERMINAL='joint_motion_capacity010_terminal_v1'
CHECKPOINT='joint_motion_capacity010_checkpoint_v1'
WEIGHTING=dict(schema='joint010_per_record_spatial_weight_v1',
    by_candidate={
        'LP32_003':dict(schema='uniform_full_latent_spatial_weight_v1',raw_weight=1.,raw_mean=1.,
            latent_shape=[1,1,64,64],same_weight_for_epsilon_and_anchor=True),
        'LP32_005':weighted009.WEIGHTING},
    policy_predeclared_before_training=True,coarse005_box_is_not_generic=True,
    rationale='003 whole-head pose uses uniform supervision;005 keeps its exact009 mouth pilot')
RECIPE=dict(weighted009.RECIPE,updates=512,microsteps=512,checkpoint_updates=[512],
    loss='per_record_normalized_epsilon_MSE + 0.1*same_record_weight_raw_G0_prediction_MSE',
    exposures_per_teacher=256,alternating_order=list(CIDS),
    shared_pair_timestep_and_noise=True,pairwise_gradient_accumulation=False,
    per_record_spatial_loss_weight=True)
BUDGET=dict(training_UNet=1026,training_microsteps=512,training_backwards=512,
    training_updates=512,additional_initial_005_zero_predictions=2,
    first_003_zero_predictions_in_training=2,fixed_measurement_predictions=0,
    distinct_training_noise_draws=256,evaluation_UNet=92,evaluation_new_images=2,new_E=0,new_VAE=0)
WEIGHTED009=('LP66_mouth_weighted_capacity009_plan001/plan.json',
    '0e495954368dadddd1e119ae9646e4546539392e33bc404b581258329464bfa1')


def expected_plan():
    from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
    from course.clfa_direction_sft_v1 import branch_probe001 as branch
    reference=binding(NS/WEIGHTED009[0])
    require(reference['sha256']==WEIGHTED009[1],'Exact frozen009 plan required')
    baseline=weighted009.validate_plan(reference)
    source=experiment.validate_plan(baseline['source_plan'])
    records=source['records']
    require([r['candidate_id'] for r in records]==list(CIDS)
        and all(r['split']=='train' for r in records),'Exactly original003/005 TRAIN records required')
    for key in ('B','prepared_B_receipt','prepared_B_conditioning','expected_B_rng_sha256','expected_pair_trace'):
        require(records[0][key]==records[1][key],'Same native B and sampling conditions required: '+key)
    require(records[1]==baseline['record'],'005 original target and inputs must remain unchanged')
    schedule=[]
    for exposure,item in enumerate(baseline['schedule'],1):
        for candidate in CIDS:
            schedule.append(dict(microstep=len(schedule)+1,candidate_id=candidate,
                teacher_microstep=exposure,timestep=item['timestep'],noise_seed=item['noise_seed']))
    require(len(schedule)==512 and len({r['noise_seed'] for r in schedule})==256,
            'Exactly256 original Gaussian draws reused across alternating pairs required')
    code=dict(baseline['code'])
    code['course/clfa_direction_sft_v1/joint_motion_capacity010.py']=binding(__file__)
    return dict(schema=SCHEMA,frozen=True,source_plan=baseline['source_plan'],
        weighted009_reference_plan=reference,records=records,recipe=RECIPE,loss_weighting=WEIGHTING,
        schedule=schedule,code=code,budget=BUDGET,
        shared_B_conditioning=records[0]['prepared_B_conditioning'],
        same_B_sampling_trace={k:records[0]['expected_pair_trace'][k] for k in branch.PAIR_FIELDS},
        initial_zero_gate=dict(other_condition='LP32_005',additional_UNet=2,
            first_training_condition='LP32_003',both_before_first_update=True),
        fixed_measurement=False,fresh_clean_G0=True,frozen_E=True,
        same_spatial006_representation=True,weighted009_checkpoint_loaded=False,
        failed_parent=False,test_or_val_used=False,A_RGB_to_G=False,Xprime_to_inference=False,
        LP_RGB_at_inference=False,automatic_followup=False,quality_improvement_claimed=False,
        shared_checkpoint_required=True,single_B_two_TRAIN_pilot_only=True,
        generalization_or_motion_control_proven=False)


def validate_plan(reference):
    from course.clfa_direction_sft_v1 import branch_probe001 as branch
    value=read_bound(branch.checked(reference))
    require(value==expected_plan(),'Frozen code/input/schedule/recipe changed')
    return value


def check_algebra():
    result=weighted009.check_algebra()
    import torch
    uniform=loss_weight_map_for(torch,'LP32_003')
    require(bool((uniform==1.).all()) and float(uniform.mean())==1.,
            '003 whole-head motion uses uniform full-latent supervision')
    require(512*2+2==BUDGET['training_UNet'] and RECIPE['accumulation']==1,
            'Actual1026 forward/512acc1 budget required')
    return dict(result,joint_training_UNet=1026,joint_updates=512,per_teacher_exposures=256)


def loss_weight_map_for(torch,candidate_id):
    require(candidate_id in CIDS,'Only the two predeclared TRAIN conditions may select a weight')
    if candidate_id=='LP32_003':
        return torch.ones((1,1,64,64),dtype=torch.float32,device='cpu')
    return weighted009.loss_weight_map(torch)


def save_checkpoint(runtime, named, path, plan_ref):
    from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
    require(not path.exists(), 'Never overwrite final checkpoint')
    runtime.torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=512, microsteps=512,
        accumulation=1, trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
        clean_G0=True, failed_parent=False, loss_weighting=WEIGHTING, quality_improvement_claimed=False), path)
    ref = binding(path)
    save_new(str(path)+'.json', dict(checkpoint=ref, plan=plan_ref, updates=512,
        microsteps=512, accumulation=1, trainable_hashes=experiment.hashes(named)))
    return ref


def load_checkpoint(runtime, named, reference, plan_ref, trained):
    from course.clfa_direction_sft_v1 import branch_probe001 as branch
    from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
    from course.clfa_direction_sft_v1.runtime import tensor_sha
    branch.checked(reference)
    value = runtime.torch.load(reference['path'], map_location='cpu', weights_only=True)
    require(set(value) == {'schema','plan','updates','microsteps','accumulation','trainable_state',
                          'clean_G0','failed_parent','loss_weighting','quality_improvement_claimed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == value['microsteps'] == 512 and value['accumulation'] == 1
        and value['clean_G0'] is True and value['failed_parent'] is False and value['loss_weighting'] == WEIGHTING
        and value['quality_improvement_claimed'] is False and set(value['trainable_state']) == set(named),
        'Only this complete acc1 final and the exact266 tensor whitelist may load')
    sidecar = read_bound(binding(str(reference['path'])+'.json'))
    wanted = {n:tensor_sha(v) for n,v in value['trainable_state'].items()}
    require(sidecar == dict(checkpoint=reference, plan=plan_ref, updates=512, microsteps=512,
        accumulation=1, trainable_hashes=wanted) and wanted == trained['final_trainable_hashes'],
        'Final tensor hashes must match sidecar and genuine training terminal')
    with runtime.torch.no_grad():
        for name,p in named.items():
            v = value['trainable_state'][name]
            require(v.shape == p.shape and v.dtype == p.dtype and bool(v.isfinite().all()),
                    'Exact finite final tensor required')
            p.copy_(v.to(p.device)); p.grad = None
    require(experiment.hashes(named) == wanted, 'Exact new-process final load failed')


def validate_training(reference, checkpoint_ref, plan_ref):
    from course.clfa_direction_sft_v1 import branch_probe001 as branch
    value = read_bound(branch.checked(reference))
    branch.checked(checkpoint_ref)
    require(value['schema'] == TERMINAL and value['mode'] == 'train' and value['completed'] is True
        and value['plan'] == plan_ref and value['updates'] == value['microsteps'] == value['backwards'] == 512
        and value['actual_UNet'] == 1026 and value['new_images'] == 0 and value['optimizer_created'] is True
        and value['final_checkpoint'] == checkpoint_ref and value['frozen_exact'] is True
        and value['cleanup_frozen'] is True and value['all_gradients_None'] is True
        and value['zero_first_correct_raw_exact'] is True and value['first_gradient_gate_passed'] is True
        and value['zero_other_condition_raw_exact'] is True and value['zero_initial_both_conditions_exact'] is True
        and value['per_teacher_updates'] == {cid:256 for cid in CIDS}
        and not any(k in value for k in ('error','cleanup_error','artifact_error')),
        'Genuine complete bounded training required before separate final evaluation')
    require(Path(checkpoint_ref['path']).parent == Path(reference['path']).parent
        and Path(checkpoint_ref['path']).name == 'final.pt', 'Final must belong to this training')
    return value


def execute(plan_ref,output,mode,*,checkpoint_ref=None,training_terminal_ref=None):
    plan=validate_plan(plan_ref)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
        'Root-only original GPU0/ResourceGuard environment required')
    require(mode in ('train','evaluate'),'Separate explicit finite modes required')
    trained=validate_training(training_terminal_ref,checkpoint_ref,plan_ref) if mode=='evaluate' else None
    out=Path(output).resolve();require(out.parent==NS.resolve(),'Exclusive direct output namespace required')
    out.mkdir(exist_ok=False)
    report=dict(schema=TERMINAL,mode=mode,plan=plan_ref,completed=False,pid=os.getpid(),
        updates=0,microsteps=0,backwards=0,actual_UNet=0,new_images=0,optimizer_created=False,
        E_extractions=0,VAE_encodes=0,A_RGB_to_G=False,Xprime_to_inference=False,
        test_or_val_used=False,loss_weighting=WEIGHTING,quality_improvement_claimed=False,
        automatic_followup=False,started_utc=datetime.now(timezone.utc).isoformat())
    save_new(out/'execution_plan.json',dict(report))
    runtime,named,before,snapshot,torch=None,{},None,None,None
    payload=dict(schema='joint_motion_capacity010_actual_tensors_v1',plan=plan_ref,
        candidate_ids=list(CIDS),zero_gates={}) if mode=='train' else None
    started=time.monotonic()
    try:
        from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
        from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime
        from course.clfa_direction_sft_v1 import branch_probe001 as branch
        from course.clfa_direction_sft_v1 import training as helpers
        from course.clfa_direction_sft_v1.runtime import tensor_sha
        source=experiment.validate_plan(plan['source_plan'])
        # Student inference loads only E maps and B; no cached teacher targets.
        entries=experiment.load_motion_maps(source) if mode=='evaluate' else experiment.load_inputs(source)
        require([r['candidate_id'] for r in entries]==list(CIDS),'Exactly two original conditions in frozen order required')
        entries={r['candidate_id']:r for r in entries}
        runtime=Runtime(out/'runtime',read_bound(source['training_plan'])['assets'])
        torch=runtime.torch;named=runtime.install_trainables(seed=RECIPE['seed'])
        initial=experiment.hashes(named)
        for entry in entries.values():
            entry['maps']={s:v.to(runtime.empty.device).detach() for s,v in entry['maps'].items()}
        prepared=branch.load_B(runtime,plan['records'][0])
        require(prepared['original_conditioning']==plan['shared_B_conditioning'],
                'Both actions must use one original B preparation')
        with runtime.guard.work('capacity010_frozen_before',gpu_compute=False):
            before=helpers.fingerprint(runtime,named)
        snapshot=runtime._sample_snapshot()
        report.update(frozen_before=before,initial_trainable_hashes=initial)
        experiment.frozen(runtime,named)
        if mode=='train':
            require(all(torch.equal(e['B_concat'],prepared['B_concat']) for e in entries.values()),
                    'Both teacher caches must use exact same native B context')
            raw_weights={cid:loss_weight_map_for(torch,cid).to(runtime.empty.device) for cid in CIDS}
            weight_hashes={cid:tensor_sha(raw_weights[cid]) for cid in CIDS}
            payload.update(raw_loss_weights={cid:raw_weights[cid].cpu().clone() for cid in CIDS},
                raw_loss_weight_sha256_by_candidate=weight_hashes,
                loss_weighting=WEIGHTING,B_concat_sha256=tensor_sha(prepared['B_concat']),
                map_hashes={cid:entries[cid]['map_tensor_hashes'] for cid in CIDS},
                target_latents={cid:entries[cid]['teacher_latent'].cpu().clone() for cid in CIDS})
            report.update(raw_loss_weight_sha256_by_candidate=weight_hashes)
            # The005 check adds exactly two forwards. The003 check is the first
            # actual training micro below; both finish before the first update.
            gate=plan['schedule'][1];other=entries['LP32_005']
            with runtime.guard.work('capacity010_initial005_zero'),torch.no_grad():
                state,t,noise=experiment.state_for(runtime,other,gate['timestep'],gate['noise_seed'])
                raw=runtime.predict(prepared,None,state,t,weights_on=False)
                correct=runtime.predict(prepared,other['maps'],state,t,weights_on=True)
                require(torch.equal(raw,correct),'Fresh005 zero adapter must exactly equal rawG0 before updates')
                payload['zero_gates']['LP32_005']=dict(state=state.cpu().clone(),noise=noise.cpu().clone(),
                    timestep=t.cpu().clone(),raw=raw.cpu().clone(),correct=correct.cpu().clone())
            report['zero_other_condition_raw_exact']=True
            optimizer=torch.optim.AdamW([
                dict(params=[p for n,p in named.items() if n.startswith('spatial.')],lr=1e-3),
                dict(params=[p for n,p in named.items() if n.startswith('lora_native.')],lr=1e-4)],
                betas=(.9,.999),eps=1e-8,weight_decay=0.)
            report.update(optimizer_created=True,clipped_updates=0,maximum_preclip_norm=0.,
                per_teacher_updates={cid:0 for cid in CIDS},
                training_slots=[dict(microstep=r['microstep'],candidate_id=r['candidate_id'],status='unattempted')
                    for r in plan['schedule']])
            optimizer.zero_grad(set_to_none=True)
            for scheduled,slot in zip(plan['schedule'],report['training_slots']):
                cid=scheduled['candidate_id'];entry=entries[cid];slot['status']='attempted'
                raw_weight=raw_weights[cid];weight_sha=weight_hashes[cid]
                with runtime.guard.work('capacity010_micro_'+str(scheduled['microstep'])):
                    state,t,noise=experiment.state_for(runtime,entry,scheduled['timestep'],scheduled['noise_seed'])
                    with torch.no_grad():raw=runtime.predict(prepared,None,state,t,weights_on=False).detach()
                    predicted=runtime.predict(prepared,entry['maps'],state,t,weights_on=True)
                    if scheduled['microstep']==1:
                        require(cid=='LP32_003' and report['zero_other_condition_raw_exact']
                            and torch.equal(raw,predicted),'Both fresh conditions must pass zeroG0 equivalence before first update')
                        report.update(zero_first_correct_raw_exact=True,zero_initial_both_conditions_exact=True)
                        payload['zero_gates'][cid]=dict(state=state.cpu().clone(),noise=noise.cpu().clone(),
                            timestep=t.cpu().clone(),raw=raw.cpu().clone(),correct=predicted.detach().cpu().clone())
                    epsilon=weighted009.weighted_mse(predicted-noise,raw_weight)
                    anchor=weighted009.weighted_mse(predicted-raw,raw_weight)
                    loss=epsilon+.1*anchor
                    require(bool(loss.isfinite()) and loss.requires_grad,'Finite connected weighted denoising required')
                    loss.backward();report['backwards']+=1;report['microsteps']+=1
                    gradients=experiment.gradients(named)
                    if scheduled['microstep']==1:
                        heads={n:v for n,v in gradients['per_tensor'].items() if n.startswith('spatial.heads.')}
                        require(len(heads)==8 and all(v>0 and math.isfinite(v) for v in heads.values())
                            and gradients['LoRA_norm']>0,'All8 head terminals and nativeLoRA need finite nonzero first gradients')
                        report.update(first_gradient_gate_passed=True,first_gradients=gradients)
                        payload['first_micro']=dict(candidate_id=cid,state=state.cpu().clone(),noise=noise.cpu().clone(),
                            timestep=t.cpu().clone(),raw=raw.cpu().clone(),correct=predicted.detach().cpu().clone(),
                            gradients={n:p.grad.detach().cpu().clone() for n,p in named.items()})
                    norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.))
                    require(math.isfinite(norm),'Finite preclip gradient norm required')
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                    report['updates']+=1;report['per_teacher_updates'][cid]+=1
                    report['clipped_updates']+=int(norm>1.)
                    report['maximum_preclip_norm']=max(report['maximum_preclip_norm'],norm)
                    row=dict(microstep=scheduled['microstep'],update=report['updates'],candidate_id=cid,
                        teacher_microstep=scheduled['teacher_microstep'],timestep=int(t[0]),
                        loss=float(loss.detach()),weighted_epsilon_MSE=float(epsilon.detach()),
                        weighted_anchor_MSE=float(anchor.detach()),epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                        anchor_MSE=float((predicted.detach()-raw).square().mean()),raw_loss_weight_sha256=weight_sha,
                        preclip_norm=norm,gradients=gradients,state_sha256=tensor_sha(state),
                        noise_sha256=tensor_sha(noise),maps=entry['map_tensor_hashes'])
                    slot.update(status='completed',update=report['updates'])
                with (out/'training.jsonl').open('a',encoding='utf8') as stream:
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(dict(microstep=report['microsteps'],updates=report['updates'],
                    candidate_id=cid,loss=row['loss'])),flush=True)
            require(runtime.unet_calls==1026 and report['updates']==report['microsteps']==report['backwards']==512
                and report['per_teacher_updates']=={cid:256 for cid in CIDS},'Exact finite joint512/1026 budget required')
            report['final_trainable_hashes']=experiment.hashes(named)
            report['changed_spatial_tensors']=sum(initial[n]!=tensor_sha(p) for n,p in named.items() if n.startswith('spatial.'))
            report['changed_LoRA_tensors']=sum(initial[n]!=tensor_sha(p) for n,p in named.items() if n.startswith('lora_native.'))
            require(report['changed_spatial_tensors']>0 and report['changed_LoRA_tensors']>0,'Both G groups must update')
            report['final_checkpoint']=save_checkpoint(runtime,named,out/'final.pt',plan_ref)
        else:
            load_checkpoint(runtime,named,checkpoint_ref,plan_ref,trained)
            snapshot=runtime._sample_snapshot()
            report.update(checkpoint=checkpoint_ref,training_terminal=training_terminal_ref,
                checkpoint_load_exact=True,records=[dict(candidate_id=cid,status='unattempted') for cid in CIDS])
            hashes=experiment.hashes(named)
            for row,slot in zip(plan['records'],report['records']):
                cid=row['candidate_id'];entry=entries[cid];slot['status']='attempted'
                directory=out/cid;directory.mkdir()
                result=runtime.sample(prepared,entry['maps'],seed=0,weights_on=True)
                from torchvision.utils import save_image
                save_image((result['output_tensor'][0]+1)/2,directory/'C.png')
                save_new(directory/'audit.json',result['audit'])
                slot.update(output=binding(directory/'C.png'),audit=binding(directory/'audit.json'),reuse_G0=row['reuse_G0'])
                report['new_images']+=1
                require(all(result['audit'][key]==row['expected_pair_trace'][key] for key in branch.PAIR_FIELDS),
                    'Each original B/initial/all46noise/time trace must match G0 exactly')
                require(experiment.hashes(named)==hashes,'One identical final must remain loaded for both actions')
                slot.update(status='generated',paired_original_trace_exact=True)
            require(runtime.unet_calls==92 and report['new_images']==2,'Exactly2 images/92 native forwards required')
            report['shared_checkpoint_two_actions']=True
        report['completed']=True
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for slot in report.get('training_slots',[])+report.get('records',[]):
            if slot['status']=='attempted':slot.update(status='failed',error=report['error'])
    finally:
        if runtime is not None:
            report['actual_UNet']=runtime.unet_calls
            try:
                experiment.clear(named);experiment.frozen(runtime,named)
                current=runtime._sample_snapshot()
                require(snapshot is not None and current['forwards']==snapshot['forwards']
                    and current['lora_flags']==snapshot['lora_flags'] and not runtime.spatial_route._bound
                    and not runtime.sampling,'Original callables/flags/scopes must restore')
                if mode=='evaluate':runtime._assert_sample_restored(snapshot)
                with runtime.guard.work('capacity010_frozen_after',gpu_compute=False):
                    after=helpers.fingerprint(runtime,named)
                require(before is not None and before==after,'Frozen base fingerprint changed')
                require(all(p.grad is None for p in runtime.model.parameters()),'All gradients must clear')
                report.update(frozen_after=after,frozen_exact=True,all_gradients_None=True,
                    cleanup_frozen=True,flags_callables_restored=True)
            except BaseException as error:
                report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error),
                    cleanup_traceback=traceback.format_exc())
            try:
                runtime.close();report['runtime_closed']=True
            except BaseException as error:
                report.update(completed=False,runtime_close_error=type(error).__name__+': '+str(error))
        if torch is not None and payload is not None:
            try:
                torch.save(payload,out/'actual_tensors.pt')
                report.update(actual_tensors=binding(out/'actual_tensors.pt'),partial_tensors_retained=not report['completed'])
            except BaseException as error:
                report.update(completed=False,artifact_error=type(error).__name__+': '+str(error))
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',report)
    return report,binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path)
    parser.add_argument('--check-algebra',action='store_true')
    parser.add_argument('--plan',type=Path); parser.add_argument('--plan-sha')
    parser.add_argument('--out',type=Path); parser.add_argument('--execute',choices=['train','evaluate'])
    parser.add_argument('--checkpoint',type=Path); parser.add_argument('--training-terminal',type=Path)
    args = parser.parse_args()
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES'] = ''
    require(not (args.execute and (args.freeze_plan or args.check_algebra)), 'Choose one explicit operation')
    if args.check_algebra:
        print(json.dumps(check_algebra())); return 0
    if args.freeze_plan:
        plan = expected_plan(); out = args.freeze_plan.resolve()
        require(out.parent == NS.resolve(), 'Exclusive direct new plan namespace required')
        out.mkdir(exist_ok=False); save_new(out/'plan.json',plan); ref = binding(out/'plan.json')
        train_out = NS/'LP66_joint_motion_capacity010_train001'
        eval_out = NS/'LP66_joint_motion_capacity010_eval001'
        common = [str(ROOT/'.envs/face_diffusion/bin/python'),'-m','course.clfa_direction_sft_v1.joint_motion_capacity010',
            '--plan',ref['path'],'--plan-sha',ref['sha256']]
        save_new(out/'root_commands_PREPARED_ONLY.json',dict(prepared_only=True,plan=ref,source=binding(__file__),
            train_argv=common+['--out',str(train_out),'--execute','train'],
            evaluate_argv=common+['--out',str(eval_out),'--execute','evaluate','--checkpoint',str(train_out/'final.pt'),
                '--training-terminal',str(train_out/'terminal_report.json')],
            required_environment=dict(CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'),budget=BUDGET,
            root_resource_recheck_required=True,training_exit_before_evaluation=True,automatic_execution=False))
        print(json.dumps(dict(plan=ref,command_pack=binding(out/'root_commands_PREPARED_ONLY.json'),models_loaded=False))); return 0
    if args.execute:
        require(args.plan and args.plan.is_absolute() and args.plan_sha and args.out and args.out.is_absolute(),
                'Root must bind explicit absolute plan/output and plan SHA')
        require(args.execute != 'train' or (args.checkpoint is None and args.training_terminal is None),
                'Training must start from clean G0, with no parent checkpoint or previous terminal')
        report,terminal = execute(dict(path=str(args.plan),sha256=args.plan_sha),args.out,args.execute,
            checkpoint_ref=binding(args.checkpoint) if args.checkpoint else None,
            training_terminal_ref=binding(args.training_terminal) if args.training_terminal else None)
        print(json.dumps(dict(completed=report['completed'],terminal=terminal,actual_UNet=report['actual_UNet'],updates=report['updates'])));
        return 0 if report['completed'] else 1
    if args.plan:
        require(args.plan_sha, 'Explicit frozen plan SHA required')
        validate_plan(dict(path=str(args.plan.resolve()),sha256=args.plan_sha))
    print(json.dumps(dict(prepared_only=True,source=binding(__file__),recipe=RECIPE,budget=BUDGET,
        models_loaded=False,GPU_used=False,automatic_execution=False,waiting_started=False)))
    return 0


if __name__ == '__main__':raise SystemExit(main())
