"""One fixed broad-mouth loss allocation pilot; no automatic follow-up.

Fresh same G0 and exact capacity008 initialization/schedule/optimizer/E/maps.
Only both denoising and .1 G0-anchor spatial weighting change: raw weight4
inside one predeclared TRAIN005 lower-face box, weight1 elsewhere, /mean1.375.
This hand-defined coarse latent box is not an anatomical mask or a generic
motion method. One target cannot establish E causality or generalization.
Inspection/freezing/checks are CPU-only; only explicit root modes load G.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new

NS = ROOT/'outputs/course/clfa_direction_sft_v1'
CID = 'LP32_005'
SCHEMA = 'mouth_weighted_capacity009_plan_v1'
TERMINAL = 'mouth_weighted_capacity009_terminal_v1'
CHECKPOINT = 'mouth_weighted_capacity009_checkpoint_v1'
SOURCE = ('LP66_spatial006_SFT_plan002/plan.json',
    '1dd5ab10789bf5af5b0856678f87cb09a6deb67f03077dd337c31a5acbea3482')
DIAGNOSTIC = ('LP66_spatial006_state_diagnostic007_run001/terminal_report.json',
    'f7f56ceb9199aa1d59b561dd83ee336a1288edc69bd7a173b5dc8193f44e31cf')
ACTUAL_TENSORS_SHA = '18384f114cb97ecee574e513a729db85bd122891ed3106f06b6f250f85104e6a'
RECIPE = dict(seed=20261030, updates=256, microsteps=256, accumulation=1,
    spatial_learning_rate=1e-3, LoRA_learning_rate=1e-4, weight_decay=0.,
    betas=[.9,.999], eps=1e-8, gradient_clip_norm=1., precision='FP32',
    loss='normalized_mouth_weighted_epsilon_MSE + 0.1*same_weight_raw_G0_prediction_MSE',
    checkpoint_updates=[256], clean_G0=True, failed_parent=False,
    same_capacity008_learning_rates=True, empirical_weight_not_proven_repair=True, auxiliary_pair_loss=False,
    decoded_loss=False, automatic_extension=False)
BUDGET = dict(training_UNet=516, training_microsteps=256, training_backwards=256,
    training_updates=256, initial_fixed_raw_predictions=2, final_fixed_G1_predictions=2,
    evaluation_UNet=46, evaluation_new_images=1, new_E=0, new_VAE=0)


def derive(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],
                          'big') & 0x7fffffffffffffff


WEIGHTING = dict(schema='fixed_coarse_lower_face_spatial_weight_v1',
    raw_inside_weight=4., raw_outside_weight=1., raw_mean=1.375,
    RGB_box_xyxy=[160,288,416,416], latent_box_xyxy=[20,36,52,52],
    latent_shape=[1,1,64,64], mouth_grid_fraction=.125,
    mouth_loss_mass_fraction=4./11., same_weight_for_epsilon_and_anchor=True,
    per_tensor_reduction='mean(raw_weight*error.square())/mean(raw_weight)',
    hand_defined_single_TRAIN_pilot=True, anatomical_mask=False,
    general_spatial_weighting_method=False, automatically_tuned=False)
CAPACITY008 = ('LP66_single_teacher_capacity008_plan001/plan.json',
    '67cc7ebd100bc4df1cf42b585804a8febea8666191e1573b40eb618006188e1e')
REGION_EVIDENCE = ('LP66_capacity008_region_decomposition009_CPU001/report.json',
    '4a6993ac9708f37ae21f1c14c505a1921ea2205596245155aef065ced0a10c2c')


def loss_weight_map(torch):
    weight = torch.ones((1,1,64,64),dtype=torch.float32,device='cpu')
    weight[:,:,36:52,20:52] = 4.
    require(float(weight.mean()) == 1.375 and int((weight == 4.).sum()) == 512,
            'Exact predeclared broad lower-face allocation required')
    return weight


def weighted_mse(error, raw_weight):
    return (raw_weight*error.square()).mean()/raw_weight.mean()


def check_algebra():
    import torch
    require(not torch.cuda.is_initialized(), 'CPU scalar/tensor check only')
    w = loss_weight_map(torch).double()
    error = torch.ones((1,4,64,64),dtype=torch.float64,requires_grad=True)
    value = weighted_mse(error,w)
    require(float(value) == 1., 'Mean-normalized constant error must retain global scale')
    gradient, = torch.autograd.grad(value,error)
    require(math.isclose(float(gradient[0,0,36,20]/gradient[0,0,0,0]),4.),
            'Mouth-to-outside gradient allocation must be four')
    require(math.isclose(float(w[:,:,36:52,20:52].sum()/w.sum()),4./11.),
            'Exact fixed mouth loss mass required')
    for eps, raw in ((3., -2.), (-.4, 1.7)):
        optimum = (eps+.1*raw)/1.1
        for scalar_weight in (1./1.375,4./1.375):
            derivative = scalar_weight*((optimum-eps)+.1*(optimum-raw))
            require(abs(derivative) < 1e-12, 'Same-weight anchor derivative mismatch')
        require(math.isclose(optimum-raw,(eps-raw)/1.1), 'Anchor correction mismatch')
    require(256*2+2+2 == BUDGET['training_UNet'] and RECIPE['accumulation'] == 1,
            'Bounded acc1 budget mismatch')
    require(not torch.cuda.is_initialized(), 'CPU check must not initialize CUDA')
    return dict(passed=True, scalar_cases=2, spatial_weight_gradient_ratio=4.,
        raw_weight_mean=1.375, mouth_loss_mass=4./11., models_loaded=False,
        CUDA_initialized=False, new_model_forwards=0)


def expected_plan():
    from course.clfa_direction_sft_v1 import single_teacher_capacity008 as capacity008
    baseline_ref = binding(NS/CAPACITY008[0])
    require(baseline_ref['sha256'] == CAPACITY008[1], 'Exact frozen capacity008 plan required')
    baseline = capacity008.validate_plan(baseline_ref)
    require(baseline['record']['candidate_id'] == CID and baseline['record']['split'] == 'train'
        and baseline['record']['sample_id'] == 'train_14583', 'Exactly original single TRAIN005 required')
    evidence_ref = binding(NS/REGION_EVIDENCE[0])
    require(evidence_ref['sha256'] == REGION_EVIDENCE[1], 'Exact already-completed CPU region evidence required')
    # Evidence and original fixed archive references are metadata only. The
    # evaluation never deserializes any teacher/archive or computes loss weights.
    code = dict(baseline['code'])
    code['course/clfa_direction_sft_v1/mouth_weighted_capacity009.py'] = binding(__file__)
    require(baseline['budget'] == BUDGET and baseline['recipe']['seed'] == RECIPE['seed'],
            'Unchanged finite budget and initialization seed required')
    return dict(schema=SCHEMA, frozen=True, source_plan=baseline['source_plan'],
        capacity008_reference_plan=baseline_ref, decision_evidence=evidence_ref,
        record=baseline['record'], recipe=RECIPE, loss_weighting=WEIGHTING,
        schedule=baseline['schedule'], code=code, budget=BUDGET,
        fixed_measurement=baseline['fixed_measurement'],
        fresh_clean_G0=True, frozen_E=True, same_spatial006_representation=True,
        only_training_change_from_capacity008='same normalized broad-mouth weight on epsilon and .1 anchor',
        exact_capacity008_initialization_schedule_and_optimizer=True,
        capacity008_checkpoint_loaded=False, test_or_val_used=False, A_RGB_to_G=False,
        Xprime_to_inference=False, LP_RGB_at_inference=False, automatic_followup=False,
        quality_improvement_claimed=False, single_teacher_can_ignore_E=True,
        generalization_or_motion_control_proven=False)


def validate_plan(reference):
    from course.clfa_direction_sft_v1 import branch_probe001 as branch
    value = read_bound(branch.checked(reference))
    require(value == expected_plan(), 'Frozen code/input/schedule/recipe changed')
    return value


def save_checkpoint(runtime, named, path, plan_ref):
    from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
    require(not path.exists(), 'Never overwrite final checkpoint')
    runtime.torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=256, microsteps=256,
        accumulation=1, trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
        clean_G0=True, failed_parent=False, loss_weighting=WEIGHTING, quality_improvement_claimed=False), path)
    ref = binding(path)
    save_new(str(path)+'.json', dict(checkpoint=ref, plan=plan_ref, updates=256,
        microsteps=256, accumulation=1, trainable_hashes=experiment.hashes(named)))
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
        and value['updates'] == value['microsteps'] == 256 and value['accumulation'] == 1
        and value['clean_G0'] is True and value['failed_parent'] is False and value['loss_weighting'] == WEIGHTING
        and value['quality_improvement_claimed'] is False and set(value['trainable_state']) == set(named),
        'Only this complete acc1 final and the exact266 tensor whitelist may load')
    sidecar = read_bound(binding(str(reference['path'])+'.json'))
    wanted = {n:tensor_sha(v) for n,v in value['trainable_state'].items()}
    require(sidecar == dict(checkpoint=reference, plan=plan_ref, updates=256, microsteps=256,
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
        and value['plan'] == plan_ref and value['updates'] == value['microsteps'] == value['backwards'] == 256
        and value['actual_UNet'] == 516 and value['new_images'] == 0 and value['optimizer_created'] is True
        and value['final_checkpoint'] == checkpoint_ref and value['frozen_exact'] is True
        and value['cleanup_frozen'] is True and value['all_gradients_None'] is True
        and value['zero_first_correct_raw_exact'] is True and value['first_gradient_gate_passed'] is True
        and not any(k in value for k in ('error','cleanup_error','artifact_error')),
        'Genuine complete bounded training required before separate final evaluation')
    require(Path(checkpoint_ref['path']).parent == Path(reference['path']).parent
        and Path(checkpoint_ref['path']).name == 'final.pt', 'Final must belong to this training')
    return value


def execute(plan_ref, output, mode, *, checkpoint_ref=None, training_terminal_ref=None):
    plan = validate_plan(plan_ref)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
        'Root-only original GPU0/ResourceGuard environment required')
    trained = validate_training(training_terminal_ref, checkpoint_ref, plan_ref) if mode == 'evaluate' else None
    require(mode in ('train','evaluate'), 'Separate explicit bounded modes only')
    out = Path(output).resolve()
    require(out.parent == NS.resolve(), 'Exclusive new direct output namespace required')
    out.mkdir(exist_ok=False)
    report = dict(schema=TERMINAL, mode=mode, plan=plan_ref, completed=False, pid=os.getpid(),
        updates=0, microsteps=0, backwards=0, actual_UNet=0, new_images=0, optimizer_created=False,
        E_extractions=0, VAE_encodes=0, A_RGB_to_G=False, Xprime_to_inference=False,
        test_or_val_used=False, loss_weighting=WEIGHTING, quality_improvement_claimed=False, automatic_followup=False,
        started_utc=datetime.now(timezone.utc).isoformat())
    save_new(out/'execution_plan.json',dict(report))
    runtime, named, before, snapshot, torch = None, {}, None, None, None
    payload = dict(schema='mouth_weighted_capacity009_actual_tensors_v1', plan=plan_ref,
                   candidate_id=CID, fixed_states={}) if mode == 'train' else None
    started = time.monotonic()
    try:
        from course.clfa_direction_sft_v1.lp_spatial_condition006 import experiment
        from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime
        from course.clfa_direction_sft_v1 import branch_probe001 as branch
        from course.clfa_direction_sft_v1 import training as helpers
        from course.clfa_direction_sft_v1.runtime import tensor_sha
        source = experiment.validate_plan(plan['source_plan'])
        # Evaluation loads only detached motion maps and B, never target cache/archive.
        entries = experiment.load_motion_maps(source) if mode == 'evaluate' else experiment.load_inputs(source)
        selected = [entry for entry in entries if entry['candidate_id'] == CID]
        require(len(selected) == 1, 'Select exactly005 by ID, never records[0]')
        entry = selected[0]
        runtime = Runtime(out/'runtime',read_bound(source['training_plan'])['assets'])
        torch = runtime.torch
        named = runtime.install_trainables(seed=RECIPE['seed'])
        initial = experiment.hashes(named)
        entry['maps'] = {s:v.to(runtime.empty.device).detach() for s,v in entry['maps'].items()}
        prepared = branch.load_B(runtime,plan['record'])
        with runtime.guard.work('capacity009_frozen_before',gpu_compute=False):
            before = helpers.fingerprint(runtime,named)
        snapshot = runtime._sample_snapshot()
        report.update(frozen_before=before, initial_trainable_hashes=initial)
        experiment.frozen(runtime,named)
        if mode == 'train':
            require(torch.equal(entry['B_concat'],prepared['B_concat']), 'Exact cached training/prediction B context required')
            branch.checked(plan['fixed_measurement']['actual_tensors'])
            archive = torch.load(plan['fixed_measurement']['actual_tensors']['path'],map_location='cpu',weights_only=True)
            require(archive['schema'] == 'spatial006_state_diagnostic007_actual_tensors_v1'
                and tensor_sha(archive['target_latents'][CID]) == tensor_sha(entry['teacher_latent'])
                and archive['B_concat_sha256'] == tensor_sha(prepared['B_concat'])
                and archive['map_hashes'][CID] == entry['map_tensor_hashes'], 'Exact diagnostic target/B/map provenance required')
            raw_loss_weight = loss_weight_map(torch).to(runtime.empty.device)
            payload.update(raw_loss_weight=raw_loss_weight.detach().cpu().clone(),
                raw_loss_weight_sha256=tensor_sha(raw_loss_weight), loss_weighting=WEIGHTING)
            report.update(raw_loss_weight_sha256=tensor_sha(raw_loss_weight))
            payload.update(measurement_source=plan['fixed_measurement'], target_latent=entry['teacher_latent'].detach().cpu().clone(),
                B_concat_sha256=tensor_sha(prepared['B_concat']), map_hashes=entry['map_tensor_hashes'])
            with torch.no_grad():
                for timestep in (400,950):
                    group = archive['timesteps'][str(timestep)]
                    origin = group['origins']['qX005']
                    item = {key:group[key].clone() for key in ('noise','alpha_bar','a','s')}
                    item.update(state=origin['state'].clone(), target_epsilon=origin['teacher_epsilon_targets'][CID].clone())
                    payload['fixed_states'][str(timestep)] = item
                    t = torch.tensor([timestep],device=runtime.empty.device,dtype=torch.long)
                    with runtime.guard.work('capacity009_initial_fixed_'+str(timestep)):
                        prediction = runtime.predict(prepared,None,item['state'].to(runtime.empty.device),t,weights_on=False)
                    item['initial_raw_G0'] = prediction.detach().cpu().clone()
                    item['initial_prediction_audit'] = runtime.last_prediction_audit
            del archive
            optimizer = torch.optim.AdamW([
                dict(params=[p for n,p in named.items() if n.startswith('spatial.')],lr=1e-3),
                dict(params=[p for n,p in named.items() if n.startswith('lora_native.')],lr=1e-4)],
                betas=(.9,.999),eps=1e-8,weight_decay=0.)
            report.update(optimizer_created=True,clipped_updates=0,maximum_preclip_norm=0.,
                training_slots=[dict(microstep=i,status='unattempted') for i in range(1,257)])
            optimizer.zero_grad(set_to_none=True)
            for schedule,slot in zip(plan['schedule'],report['training_slots']):
                slot['status'] = 'attempted'
                with runtime.guard.work('capacity009_micro_'+str(schedule['microstep'])):
                    state,t,noise = experiment.state_for(runtime,entry,schedule['timestep'],schedule['noise_seed'])
                    with torch.no_grad():raw = runtime.predict(prepared,None,state,t,weights_on=False).detach()
                    predicted = runtime.predict(prepared,entry['maps'],state,t,weights_on=True)
                    if schedule['microstep'] == 1:
                        require(torch.equal(raw,predicted), 'Fresh zero correct must exactly equal raw G0 before first update')
                        report['zero_first_correct_raw_exact'] = True
                    epsilon = weighted_mse(predicted-noise,raw_loss_weight)
                    anchor = weighted_mse(predicted-raw,raw_loss_weight)
                    loss = epsilon+.1*anchor
                    require(bool(loss.isfinite()) and loss.requires_grad, 'Finite connected standard denoising loss required')
                    loss.backward(); report['backwards'] += 1; report['microsteps'] += 1
                    g = experiment.gradients(named)
                    if schedule['microstep'] == 1:
                        terminals = {n:v for n,v in g['per_tensor'].items() if n.startswith('spatial.heads.')}
                        require(len(terminals) == 8 and all(v > 0 and math.isfinite(v) for v in terminals.values())
                            and g['LoRA_norm'] > 0, 'All8 head terminals and native LoRA need finite nonzero first gradients')
                        report.update(first_gradient_gate_passed=True,first_gradients=g)
                        payload['first_micro'] = dict(state=state.detach().cpu().clone(),noise=noise.detach().cpu().clone(),
                            timestep=t.cpu().clone(),raw=raw.cpu().clone(),correct=predicted.detach().cpu().clone(),
                            gradients={n:p.grad.detach().cpu().clone() for n,p in named.items()})
                    norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.))
                    require(math.isfinite(norm), 'Finite clipping norm required')
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); report['updates'] += 1
                    report['clipped_updates'] += int(norm > 1.)
                    report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'],norm)
                    row = dict(microstep=schedule['microstep'],update=report['updates'],candidate_id=CID,
                        timestep=int(t[0]),loss=float(loss.detach()),weighted_epsilon_MSE=float(epsilon.detach()),
                        weighted_anchor_MSE=float(anchor.detach()),
                        epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                        anchor_MSE=float((predicted.detach()-raw).square().mean()),
                        raw_loss_weight_sha256=tensor_sha(raw_loss_weight),preclip_norm=norm,gradients=g,
                        state_sha256=tensor_sha(state),noise_sha256=tensor_sha(noise),maps=entry['map_tensor_hashes'])
                    slot.update(status='completed',update=report['updates'])
                with (out/'training.jsonl').open('a',encoding='utf8') as stream:
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(dict(microstep=report['microsteps'],updates=report['updates'],loss=row['loss'])),flush=True)
            with torch.no_grad():
                for timestep in (400,950):
                    item = payload['fixed_states'][str(timestep)]
                    t = torch.tensor([timestep],device=runtime.empty.device,dtype=torch.long)
                    with runtime.guard.work('capacity009_final_fixed_'+str(timestep)):
                        prediction = runtime.predict(prepared,entry['maps'],item['state'].to(runtime.empty.device),t,weights_on=True)
                    item['final_G1'] = prediction.detach().cpu().clone()
                    item['final_prediction_audit'] = runtime.last_prediction_audit
            require(runtime.unet_calls == 516 and report['updates'] == report['microsteps'] == report['backwards'] == 256,
                    'Exact bounded256/516 train budget required')
            report['final_trainable_hashes'] = experiment.hashes(named)
            report['changed_spatial_tensors'] = sum(initial[n] != tensor_sha(p) for n,p in named.items() if n.startswith('spatial.'))
            report['changed_LoRA_tensors'] = sum(initial[n] != tensor_sha(p) for n,p in named.items() if n.startswith('lora_native.'))
            require(report['changed_spatial_tensors'] > 0 and report['changed_LoRA_tensors'] > 0, 'Both G groups must update')
            report['final_checkpoint'] = save_checkpoint(runtime,named,out/'final.pt',plan_ref)
        else:
            load_checkpoint(runtime,named,checkpoint_ref,plan_ref,trained)
            snapshot = runtime._sample_snapshot()
            report.update(checkpoint=checkpoint_ref,training_terminal=training_terminal_ref,
                checkpoint_load_exact=True,records=[dict(candidate_id=CID,status='attempted')])
            slot = report['records'][0]
            directory = out/CID; directory.mkdir()
            result = runtime.sample(prepared,entry['maps'],seed=0,weights_on=True)
            from torchvision.utils import save_image
            save_image((result['output_tensor'][0]+1)/2,directory/'C.png')
            save_new(directory/'audit.json',result['audit'])
            slot.update(output=binding(directory/'C.png'),audit=binding(directory/'audit.json'),
                reuse_G0=plan['record']['reuse_G0'])
            report['new_images'] = 1
            require(all(result['audit'][key] == plan['record']['expected_pair_trace'][key] for key in branch.PAIR_FIELDS),
                'Native B/initial/all46noise/time must match original G0 exactly')
            slot.update(status='generated',paired_original_trace_exact=True)
            require(runtime.unet_calls == 46, 'Exactly1 image/46 native sampling forwards required')
        report['completed'] = True
    except BaseException as error:
        report.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        for slot in report.get('training_slots',[])+report.get('records',[]):
            if slot['status'] == 'attempted':slot.update(status='failed',error=report['error'])
    finally:
        if runtime is not None:
            report['actual_UNet'] = runtime.unet_calls
            try:
                experiment.clear(named); experiment.frozen(runtime,named)
                current = runtime._sample_snapshot()
                require(snapshot is not None and current['forwards'] == snapshot['forwards']
                    and current['lora_flags'] == snapshot['lora_flags'] and not runtime.spatial_route._bound
                    and not runtime.sampling, 'Original site callables/flags/scopes must restore')
                if mode == 'evaluate':runtime._assert_sample_restored(snapshot)
                with runtime.guard.work('capacity009_frozen_after',gpu_compute=False):
                    after = helpers.fingerprint(runtime,named)
                require(before is not None and before == after, 'Frozen base fingerprint changed')
                require(all(p.grad is None for p in runtime.model.parameters()), 'All gradients must clear')
                report.update(frozen_after=after,frozen_exact=True,all_gradients_None=True,
                    cleanup_frozen=True,flags_callables_restored=True)
            except BaseException as error:
                report.update(completed=False,cleanup_error=type(error).__name__+': '+str(error),
                    cleanup_traceback=traceback.format_exc())
            try:
                runtime.close(); report['runtime_closed'] = True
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
        train_out = NS/'LP66_mouth_weighted_capacity009_train001'
        eval_out = NS/'LP66_mouth_weighted_capacity009_eval001'
        common = [str(ROOT/'.envs/face_diffusion/bin/python'),'-m','course.clfa_direction_sft_v1.mouth_weighted_capacity009',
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
