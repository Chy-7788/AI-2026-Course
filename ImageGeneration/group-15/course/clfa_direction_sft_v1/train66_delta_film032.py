"""TRAIN-only numerical-motion FiLM SFT032; preparation does not load a model.

This keeps the frozen025 teachers, own-teacher region weights, epsilon plus
same-state .1 raw-G0 anchor, all1056 scheduled draws and528 updates. The only
model-interface change is031 numerical motion delta -> four zero FiLM heads
plus the same native rank4 LoRA. Metadata freeze and model execution are
separate explicit root actions. No automatic sampling or evaluation exists.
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

from .lp_spatial_condition006 import prepare as geometry
from . import train66_region_sft025 as teacher025
from . import train66_standard_sft020 as standard020

ROOT = geometry.ROOT
NS = geometry.NS
SCHEMA = 'train66_delta_film032_plan_v1'
TERMINAL = 'train66_delta_film032_actual_terminal_v1'
CHECKPOINT = 'train66_delta_film032_checkpoint_v1'
BASE025 = dict(path='outputs/course/clfa_direction_sft_v1/LP66_region_sft025_plan001/plan.json',
    sha256='693315a0933d0004a495d31ea4fe92ffd57a39daff8fba6729cf385e2ce29aa7')
BASE025_SOURCE_SHA = 'd7069eee5105c0931d40dbd53877b24c95d6a9324bf46eab6a9f4bd895e1ef61'
RECIPE = dict(teacher025.RECIPE)
RECIPE['motion_film_learning_rate'] = RECIPE.pop('spatial_and_gate_learning_rate')
BUDGET = dict(teacher025.BUDGET)
INTERFACE = dict(name='motion_delta_film031', condition_shape=[1, 63], condition_dtype='float32',
    condition='TRAIN-normalized frozen LP post-stitch target-minus-B keypoint delta; not legacy DECA E63',
    scales=[64, 32, 16, 8], native_channels=[320, 640, 1280, 1280],
    formula='h * (1 + gamma(delta_standardized)) + beta(delta_standardized)',
    film_initialization='All four direct linear head weights and biases exactly zero',
    film_tensors=8, film_parameters=450560, native_LoRA_tensors=256, native_LoRA_parameters=829952,
    joint_tensors=264, joint_parameters=1280512, original_native_LoRA_initialization_required=True,
    old_heatmap_or_hidden_time_gate_loaded=False)
FILM_SHAPES = {
    'film.heads.'+str(scale)+'.'+kind: ([2*channels, 63] if kind == 'weight' else [2*channels])
    for scale, channels in zip(INTERFACE['scales'], INTERFACE['native_channels'])
    for kind in ('weight', 'bias')}


def expected_plan(motion_manifest_ref, motion_terminal_ref):
    """Validate only completed TRAIN031 sidecars; no default artifact discovery."""
    from .motion_delta_film031 import prepare as motion031
    geometry.need(geometry.binding(teacher025.__file__)['sha256'] == BASE025_SOURCE_SHA,
        'The historical025 source must remain unchanged')
    base = teacher025.validate_plan(BASE025)
    motion = motion031.validate_manifest(motion_manifest_ref, motion_terminal_ref)
    rows = motion['train_records']
    geometry.need(len(rows) == 66 and rows == motion['records']
        and all(r['split'] == 'train' for r in rows)
        and len({r['candidate_id'] for r in rows}) == 66
        and motion['comparison025_plan'] == BASE025
        and geometry.checked(motion['original_train_manifest']) == geometry.checked(base['E_manifest'])
        and motion['normalization_statistics']['fit_count'] == 66
        and motion['normalization_statistics']['fit_split'] == 'train'
        and motion['val_used_for_fit'] is False and motion['val_arrays_read'] is False,
        'Only the complete TRAIN66 motion sidecar; no VAL-derived conditions')
    by_id = {r['candidate_id']: r for r in rows}
    geometry.need(set(by_id) == {r['candidate_id'] for r in base['records']},
        'The same66 teachers and frozen019 source conditions are required')
    ordered = []
    for row in base['records']:
        sidecar = by_id[row['candidate_id']]
        geometry.need(all(sidecar[k] == row[k] for k in ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id'))
            and geometry.checked(sidecar['source_condition']) == geometry.checked(row['frozen_E_record']['condition'])
            and geometry.checked(sidecar['normalization']) == geometry.checked(motion['normalization']),
            'Each numerical delta must use its own frozen019 A/B pair and the same TRAIN normalization')
        geometry.checked(sidecar['condition'])
        ordered.append(sidecar)
    geometry.need(BUDGET == base['budget'] == standard020.BUDGET
        and teacher025.schedule_for(base['records']) == base['schedule']
        and {k: v for k, v in RECIPE.items() if k != 'motion_film_learning_rate'}
        == {k: v for k, v in base['recipe'].items() if k != 'spatial_and_gate_learning_rate'}
        and RECIPE['motion_film_learning_rate'] == base['recipe']['spatial_and_gate_learning_rate'],
        'No loss, data, noise, schedule, optimizer, learning-rate or budget change from025')
    expected_lora = {n: h for n, h in base['expected_original_266_initial_hashes'].items()
                     if n.startswith('lora_native.')}
    geometry.need(len(expected_lora) == 256, 'Bind all256 original native-LoRA initialization hashes')
    code = dict(base['code'])
    for name in ('__init__.py', 'prepare.py', 'adapter.py', 'runtime.py'):
        path = 'course/clfa_direction_sft_v1/motion_delta_film031/'+name
        code[path] = geometry.binding(path)
    code['course/clfa_direction_sft_v1/train66_delta_film032.py'] = geometry.binding(__file__)
    for reference in code.values():
        geometry.checked(reference)
    plan = dict(base)
    plan.pop('expected_original_266_initial_hashes')
    plan.pop('gate_spec', None)
    plan.update(schema=SCHEMA, frozen=True, source=geometry.binding(__file__), code=code,
        comparison025_plan=geometry.checked(BASE025), recipe=RECIPE, budget=BUDGET, interface=INTERFACE,
        expected_LoRA_initial_hashes=expected_lora, motion_manifest=geometry.checked(motion_manifest_ref),
        motion_terminal=geometry.checked(motion_terminal_ref),
        motion_normalization=geometry.checked(motion['normalization']), motion_records=ordered,
        condition_statistics_scope='Only TRAIN66; no VAL array, model or score is used by032',
        identical025_schedule=True, only_training_change='Replace018 heatmap/gate conditioning with031 numerical motion FiLM',
        numerical_LP_delta_to_G=True, legacy_DECA_E63_to_G=False, old_heatmaps_to_G=False,
        E63_to_G=False, E63_to_G_field_means='Historical legacy DECA E63, not this new LP motion-delta63',
        teacher_regions_at_inference=False, decoded_attribute_loss=False,
        selected_checkpoint='Only final528; no intermediate checkpoint selection',
        test_or_val_used=False, automatic_training=False, automatic_followup=False,
        quality_improvement_claimed=False)
    return plan


def validate_plan(reference):
    plan = geometry.read(reference)
    geometry.need(plan == expected_plan(plan['motion_manifest'], plan['motion_terminal']),
        'Frozen032 data, normalization, numerical interface, code or025 recipe changed')
    return plan


def hashes(named):
    from .runtime import tensor_sha
    return {name: tensor_sha(value) for name, value in named.items()}


def scope(runtime, named):
    route = runtime.film_route
    return dict(lora_flags=tuple(item.enabled for item in route.native_lora.values()),
        forwards={scale: ('forward' in block.__dict__, block.__dict__.get('forward'))
                  for scale, block in route.sites.items()},
        requires_grad={name: value.requires_grad for name, value in named.items()},
        bound=route._bound, sampling=runtime.sampling)


def gradient_summary(named):
    """All264 must be connected/finite; zero individual LoRA-A gradients are valid."""
    geometry.need(len(named) == 264 and all(p.grad is not None and bool(p.grad.isfinite().all())
        for p in named.values()), 'Every FiLM/LoRA tensor needs an allocated finite gradient')
    per = {name: float(p.grad.detach().double().norm()) for name, p in named.items()}
    norm = lambda prefix: math.sqrt(sum(value*value for name, value in per.items() if name.startswith(prefix)))
    return dict(per_tensor=per, FiLM_norm=norm('film.'), LoRA_norm=norm('lora_native.'),
        per_head_norm={str(scale): norm('film.heads.'+str(scale)+'.') for scale in INTERFACE['scales']},
        zero_individual_LoRA_tensors=sum(value == 0. for name, value in per.items() if name.startswith('lora_native.')))


def assert_scope(runtime, named):
    from .motion_delta_film031.adapter import assert_trainable_scope
    runtime.check_frozen()
    assert_trainable_scope(runtime.model.model.diffusion_model, named)
    geometry.need(len(named) == 264 and sum(p.numel() for p in named.values()) == 1280512
        and {name: list(p.shape) for name, p in named.items() if name.startswith('film.')} == FILM_SHAPES
        and len([name for name in named if name.startswith('lora_native.')]) == 256
        and {id(p) for p in runtime.model.parameters() if p.requires_grad} == {id(p) for p in named.values()}
        and all(not module.training for module in runtime.model.modules()),
        'Only exact264 FiLM/native-LoRA tensors train; all G modules remain eval')


def motion_bindings(plan):
    return dict(manifest=plan['motion_manifest'], terminal=plan['motion_terminal'],
        normalization=plan['motion_normalization'],
        conditions={row['candidate_id']: row['condition'] for row in plan['motion_records']})


def validate_training(terminal_ref, final_ref, plan_ref):
    value, plan = geometry.read(terminal_ref), geometry.read(plan_ref)
    geometry.checked(final_ref)
    geometry.need(value['schema'] == TERMINAL and value['completed'] is True
        and value['plan'] == plan_ref and value['final_checkpoint'] == final_ref
        and value['source'] == plan['source'] == geometry.binding(__file__)
        and plan['schema'] == SCHEMA and plan['frozen'] is True and plan['interface'] == INTERFACE
        and value['interface'] == INTERFACE and value['actual_UNet'] == 2112
        and value['raw_G0_UNet'] == value['trainable_G_UNet'] == 1056
        and value['microsteps'] == value['backwards'] == value['backward_attempts'] == value['new_noise_draws'] == 1056
        and value['updates'] == 528 and value['fresh_G0'] is True and value['failed_parent_loaded'] is False
        and value['test_or_val_used'] is False and value['legacy_DECA_E63_to_G'] is False
        and value['first_gradient_gate_passed'] is True and len(value['fresh_zero_checks']) == 2
        and value['initial_FiLM_all_zero'] is True and value['original_LoRA_initialization_exact'] is True
        and value['total_trainable_tensors'] == 264 and value['total_trainable_parameters'] == 1280512
        and len(value['final_trainable_hashes']) == 264
        and value['final_trainable_hashes'] == value['terminal_trainable_hashes']
        and value['motion_sidecars'] == motion_bindings(plan)
        and value['comparison025_plan'] == plan['comparison025_plan'] == BASE025
        and value['loss_weighting'] == plan['loss_weighting'] == teacher025.regions024.POLICY
        and value['VAE_encodes'] == value['VAE_decodes'] == value['E_extractions'] == 0
        and len(value['per_source_exposures']) == 66 and all(v == 16 for v in value['per_source_exposures'].values())
        and value['per_B_exposures'] == {'B00': 560, 'B01': 496}
        and set(value['region_weights']) == {row['candidate_id'] for row in plan['records']}
        and all(value.get(key) is True for key in ('frozen_exact', 'cleanup_frozen', 'all_gradients_None',
            'flags_callables_restored', 'files_unchanged', 'RNG_unchanged', 'runtime_closed'))
        and not any(key in value for key in ('error', 'cleanup_error', 'runtime_close_error', 'artifact_error'))
        and geometry.path_for(final_ref['path']).name == 'final.pt'
        and geometry.path_for(final_ref['path']).parent == geometry.path_for(terminal_ref['path']).parent,
        'Only genuine completed032 final528 with exact264-tensor closure')
    geometry.need(geometry.checked(value['final_checkpoint_sidecar'])
        == geometry.binding(str(geometry.path_for(final_ref['path']))+'.json'), 'Actual saved sidecar SHA is required')
    return value


def checkpoint_metadata(final_ref, plan_ref, plan, trainable_hashes):
    return dict(checkpoint=final_ref, plan=plan_ref, updates=528, microsteps=1056, backwards=1056,
        trainable_hashes=trainable_hashes, interface=INTERFACE, motion_sidecars=motion_bindings(plan),
        quality_improvement_claimed=False, semantic_success_claimed=False)


def load_checkpoint(runtime, named, final_ref, plan_ref, trained):
    """Strict final-only loading, including when the current264 tensors were cleared."""
    plan = validate_plan(plan_ref)
    assert_scope(runtime, named)
    geometry.need(trained['schema'] == TERMINAL and trained['completed'] is True
        and trained['final_checkpoint'] == final_ref and trained['plan'] == plan_ref
        and trained['motion_sidecars'] == motion_bindings(plan), 'Bind the actual completed032 terminal')
    geometry.checked(final_ref)
    geometry.checked(trained['final_checkpoint_sidecar'])
    value = runtime.torch.load(geometry.path_for(final_ref['path']), map_location='cpu', weights_only=True)
    geometry.need(set(value) == {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state',
        'clean_G0', 'failed_parent', 'interface', 'motion_sidecars', 'quality_improvement_claimed',
        'semantic_success_claimed', 'automatic_resume_allowed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == 528 and value['microsteps'] == value['backwards'] == 1056
        and value['clean_G0'] is True and value['failed_parent'] is False and value['interface'] == INTERFACE
        and value['motion_sidecars'] == motion_bindings(plan)
        and value['quality_improvement_claimed'] is False and value['semantic_success_claimed'] is False
        and value['automatic_resume_allowed'] is False and set(value['trainable_state']) == set(named),
        'Strict032 final schema; no old278/266 or intermediate weights')
    actual_hashes = hashes(value['trainable_state'])
    geometry.need(actual_hashes == trained['final_trainable_hashes']
        and geometry.read(trained['final_checkpoint_sidecar'])
        == checkpoint_metadata(final_ref, plan_ref, plan, actual_hashes), 'Exact264 tensor hashes and bound sidecar')
    with runtime.torch.no_grad():
        for name, parameter in named.items():
            tensor = value['trainable_state'][name]
            geometry.need(tensor.shape == parameter.shape and tensor.dtype == parameter.dtype
                and tensor.device.type == 'cpu' and bool(tensor.isfinite().all()), 'Exact finite CPU032 trainable tensor')
            parameter.copy_(tensor.to(parameter.device))
            parameter.grad = None
    geometry.need(hashes(named) == actual_hashes, 'All264 checkpoint tensors reloaded byte-exactly')
    assert_scope(runtime, named)


def checked_files(plan):
    refs = [*plan['code'].values(), plan['comparison025_plan'], plan['comparison020_plan'],
        plan['E_manifest'], plan['E_terminal'], plan['teacher_cache'], plan['assets_plan'],
        plan['formal_teacher_manifest'], plan['native_cache_manifest'],
        plan['motion_manifest'], plan['motion_terminal'], plan['motion_normalization'],
        plan['region_manifest'], plan['region_terminal'], *[row['arrays'] for row in plan['region_records']],
        *[row['condition'] for row in plan['motion_records']],
        *[row['source_condition'] for row in plan['motion_records']],
        *[row['native_B_condition'] for row in plan['B_records'].values()]]
    if plan['post_review_region_exclusions'] is not None:
        refs.append(plan['post_review_region_exclusions'])
    for reference in refs:
        geometry.checked(reference)


def execute(plan_ref, output, *, root_authorized_source_sha, root_reviewed_bounded_full_distribution_trial):
    geometry.need(root_reviewed_bounded_full_distribution_trial is True,
        'Root must explicitly authorize the reviewed032 bounded full-distribution training')
    geometry.need(root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Exact reviewed032 source SHA')
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
        'Original root GPU0/ResourceGuard and all three environment variables required')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new032 output; no resume or overwrite')
    out.mkdir()
    report = dict(schema=TERMINAL, source=plan['source'], plan=plan_ref, completed=False,
        interface=INTERFACE, comparison025_plan=plan['comparison025_plan'],
        motion_sidecars=motion_bindings(plan), loss_weighting=plan['loss_weighting'],
        region_manifest=plan['region_manifest'], region_terminal=plan['region_terminal'],
        post_review_region_exclusions=plan['post_review_region_exclusions'],
        pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        updates=0, microsteps=0, backwards=0, backward_attempts=0, actual_UNet=0,
        raw_G0_UNet=0, trainable_G_UNet=0, new_noise_draws=0, E_extractions=0,
        VAE_encodes=0, VAE_decodes=0, images=0, sampling_steps=0,
        fresh_G0=True, failed_parent_loaded=False, legacy_DECA_E63_to_G=False,
        numerical_LP_delta_to_G=True, old_heatmaps_to_G=False, optimizer_created=False,
        test_or_val_used=False, automatic_followup=False, quality_improvement_claimed=False,
        semantic_success_claimed=False, clipped_updates=0, maximum_preclip_norm=0.,
        per_source_exposures={row['candidate_id']: 0 for row in plan['records']},
        per_B_exposures={'B00': 0, 'B01': 0}, fresh_zero_checks=[],
        forward_film_site_entries=0, checkpoint_replay_film_site_entries=0,
        online_losses_are_not_final_matched_state_or_image_scores=True)
    geometry.save_new(out/'execution_plan.json', dict(report))
    runtime, named, torch, before, initial_scope = None, {}, None, None, None
    initial_hashes, rng_cpu, rng_cuda = None, None, None
    handles, first_evidence = [], []
    started = time.monotonic()
    try:
        import torch as torch_module
        from .motion_delta_film031.runtime import Runtime
        from .motion_delta_film031 import prepare as motion031
        from . import training as helpers
        from .runtime import tensor_sha
        torch = torch_module
        runtime = Runtime(out/'runtime', geometry.read(plan['assets_plan'])['assets'], load_farl=False)
        named = runtime.install_trainables(seed=20261030)
        assert_scope(runtime, named)
        initial_hashes, initial_scope = hashes(named), scope(runtime, named)
        geometry.need({name: value for name, value in initial_hashes.items() if name.startswith('lora_native.')}
            == plan['expected_LoRA_initial_hashes']
            and all(int(parameter.detach().count_nonzero()) == 0 for name, parameter in named.items() if name.startswith('film.')),
            'All256 same original LoRA hashes and eight exact-zero direct FiLM tensors; no failed parent')
        with runtime.guard.work('SFT032_frozen_before', gpu_compute=False):
            before = helpers.fingerprint(runtime, named)
        geometry.need(before == plan['frozen_base_fingerprint'], 'Same original frozen SD2 base fingerprint')
        report.update(initial_trainable_hashes=initial_hashes, original_LoRA_initialization_exact=True,
            initial_FiLM_all_zero=True, frozen_before=before, total_trainable_tensors=264,
            total_trainable_parameters=1280512)

        def forbid_vae(kind):
            def forbid(module, args):
                report[kind] += 1
                raise ValueError('032 uses cached teacher targets and B only; VAE forward is forbidden')
            return forbid

        handles.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        handles.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        targets = standard020.load_targets(runtime, plan)
        prepared = {bid: standard020.load_prepared_B(runtime, row) for bid, row in plan['B_records'].items()}
        conditions = {row['candidate_id']: torch.from_numpy(motion031.load_condition(row,
            normalization_ref=plan['motion_normalization'])).to(runtime.empty.device).detach()
            for row in plan['motion_records']}
        geometry.need(len(conditions) == 66 and all(value.shape == (1, 63) and value.dtype == torch.float32
            and not value.requires_grad and bool(value.isfinite().all()) for value in conditions.values()),
            'Exactly66 finite detached FP32 numerical-motion TRAIN conditions')
        condition_hashes = {cid: tensor_sha(value) for cid, value in conditions.items()}
        region_weights, region_receipts = teacher025.load_region_weights(torch, plan, runtime.empty.device)
        report.update(region_weights=region_receipts, actual_condition_hashes=condition_hashes)
        by_id = {row['candidate_id']: row for row in plan['records']}
        optimizer = torch.optim.AdamW([
            dict(params=[parameter for name, parameter in named.items() if name.startswith('film.')], lr=1e-3),
            dict(params=[parameter for name, parameter in named.items() if name.startswith('lora_native.')], lr=1e-4)],
            betas=(.9, .999), eps=1e-8, weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        report['optimizer_created'] = True
        rng_cpu, rng_cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
        for item in plan['schedule']:
            cid, micro = item['candidate_id'], item['microstep']
            row = by_id[cid]
            with runtime.guard.work('SFT032_micro_'+str(micro)):
                noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(item['noise_seed']),
                    dtype=torch.float32).to(runtime.empty.device)
                report['new_noise_draws'] += 1
                timestep = torch.tensor([item['timestep']], device=runtime.empty.device, dtype=torch.long)
                with torch.no_grad():
                    state = runtime.model.q_sample(targets[cid].to(runtime.empty.device), timestep, noise=noise).detach()
                    raw = runtime.predict(prepared[row['b_id']], conditions[cid], state, timestep, weights_on=False).detach()
                report['raw_G0_UNet'] += 1
                predicted = runtime.predict(prepared[row['b_id']], conditions[cid], state, timestep, weights_on=True)
                report['trainable_G_UNet'] += 1
                audit = runtime.last_prediction_audit
                forward_sites = audit['forward_film_site_trace_count']
                geometry.need(forward_sites == 4 and audit['actual_condition_sha256'] == condition_hashes[cid],
                    'The own actual numerical motion must reach each of four native FiLM sites')
                if micro <= 2:
                    geometry.need(report['updates'] == 0 and torch.equal(raw, predicted),
                        'Both actual fresh-zero predictions must equal G0 before the first optimizer step')
                    report['fresh_zero_checks'].append(dict(microstep=micro, candidate_id=cid, b_id=row['b_id'], exact=True))
                    first_evidence.append(dict(schedule=item, target_latent=targets[cid], condition=conditions[cid].cpu(),
                        state=state.cpu(), noise=noise.cpu(), timestep=timestep.cpu(), raw=raw.cpu(),
                        predicted=predicted.detach().cpu()))
                raw_weight = region_weights[cid]
                epsilon = teacher025.weighted_mse(predicted-noise, raw_weight)
                anchor = teacher025.weighted_mse(predicted-raw, raw_weight)
                loss = epsilon+.1*anchor
                geometry.need(bool(loss.isfinite()) and loss.requires_grad, 'Finite connected unchanged025 weighted epsilon/anchor loss')
                report['backward_attempts'] += 1
                (loss/2).backward()
                report['backwards'] += 1
                report['microsteps'] += 1
                gradients = gradient_summary(named)
                report['per_source_exposures'][cid] += 1
                report['per_B_exposures'][row['b_id']] += 1
                report['forward_film_site_entries'] += forward_sites
                report['checkpoint_replay_film_site_entries'] += max(0, len(audit['film_site_traces'])-forward_sites)
                entry = dict(item, b_id=row['b_id'], updates=report['updates'], epsilon_MSE=float(epsilon.detach()),
                    anchor_MSE=float(anchor.detach()), loss=float(loss.detach()), state_sha256=tensor_sha(state),
                    noise_sha256=tensor_sha(noise), condition_sha256=condition_hashes[cid],
                    epsilon_MSE_reduction='region_weighted_mean_div_raw_weight_mean',
                    unweighted_epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                    unweighted_anchor_MSE=float((predicted.detach()-raw).square().mean()),
                    FiLM_gradients={key: value for key, value in gradients.items() if key != 'per_tensor'},
                    region_weight=region_receipts[cid])
                if micro % 2 == 0:
                    if micro == 2:
                        geometry.need(len(report['fresh_zero_checks']) == 2 and gradients['FiLM_norm'] > 0.
                            and gradients['LoRA_norm'] > 0. and hashes(named) == initial_hashes,
                            'Fresh exact zero predictions and finite nonzero FiLM/LoRA group gradients before first update')
                        report.update(first_gradient_gate_passed=True, first_combined_gradients=gradients,
                            zero_individual_LoRA_A_gradients_are_allowed=True)
                        torch.save(dict(plan=plan_ref, records=first_evidence, gradients=gradients),
                            out/'first_accumulation_evidence.pt')
                        report['first_accumulation_evidence'] = geometry.binding(out/'first_accumulation_evidence.pt')
                        first_evidence.clear()
                    norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()), 1.))
                    geometry.need(math.isfinite(norm), 'Finite combined preclip gradient norm')
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    report['updates'] += 1
                    report['clipped_updates'] += int(norm > 1.)
                    report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'], norm)
                    entry.update(updates=report['updates'], preclip_norm=norm, combined_gradients=gradients)
                geometry.need(scope(runtime, named) == initial_scope, 'Native callable, flag and264-tensor scope restored')
                del predicted, raw, loss, epsilon, anchor, state, noise
            with (out/'training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
            print(json.dumps(dict(microstep=micro, updates=report['updates'], epoch=item['epoch'], loss=entry['loss'])), flush=True)
        geometry.need(report['microsteps'] == report['backwards'] == report['backward_attempts'] == report['new_noise_draws'] == 1056
            and report['updates'] == 528 and runtime.unet_calls == 2112
            and report['raw_G0_UNet'] == report['trainable_G_UNet'] == 1056
            and all(value == 16 for value in report['per_source_exposures'].values())
            and report['per_B_exposures'] == {'B00': 560, 'B01': 496}
            and report['VAE_encodes'] == report['VAE_decodes'] == 0,
            'Exact unchanged16-epoch/2112-forward budget and source exposures')
        final_hashes = hashes(named)
        final = out/'final.pt'
        torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=528, microsteps=1056, backwards=1056,
            trainable_state={name: parameter.detach().cpu().clone() for name, parameter in named.items()},
            clean_G0=True, failed_parent=False, interface=INTERFACE, motion_sidecars=motion_bindings(plan),
            quality_improvement_claimed=False, semantic_success_claimed=False, automatic_resume_allowed=False), final)
        final_ref = geometry.binding(final)
        geometry.save_new(str(final)+'.json', checkpoint_metadata(final_ref, plan_ref, plan, final_hashes))
        report.update(completed=True, final_checkpoint=final_ref,
            final_checkpoint_sidecar=geometry.binding(str(final)+'.json'), final_trainable_hashes=final_hashes,
            changed_FiLM_tensors=sum(initial_hashes[name] != digest for name, digest in final_hashes.items() if name.startswith('film.')),
            changed_LoRA_tensors=sum(initial_hashes[name] != digest for name, digest in final_hashes.items() if name.startswith('lora_native.')))
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in reversed(handles):
            handle.remove()
        if runtime is not None:
            report['actual_UNet'] = runtime.unet_calls
            try:
                if named:
                    pending = {name: parameter.grad.detach().cpu().clone() for name, parameter in named.items()
                               if parameter.grad is not None}
                    if pending:
                        pending_path = out/'pending_gradients_at_termination.pt'
                        torch.save(pending, pending_path)
                        report['pending_gradients_at_termination'] = geometry.binding(pending_path)
                    for parameter in named.values():
                        parameter.grad = None
                assert_scope(runtime, named)
                geometry.need(initial_scope is not None and scope(runtime, named) == initial_scope, 'Original032 scope closure')
                with runtime.guard.work('SFT032_frozen_after', gpu_compute=False):
                    after = helpers.fingerprint(runtime, named)
                geometry.need(before == after == plan['frozen_base_fingerprint']
                    and all(parameter.grad is None for parameter in runtime.model.parameters()),
                    'Unchanged original frozen G0/E files and no retained gradient')
                geometry.need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                    and torch.equal(rng_cuda, torch.cuda.get_rng_state(0)), 'Only private scheduled noise RNG may be consumed')
                geometry.need(all(tensor_sha(value) == condition_hashes[cid] for cid, value in conditions.items()),
                    'All66 detached numerical conditions unchanged')
                checked_files(plan)
                terminal_hashes = hashes(named)
                if report.get('final_trainable_hashes') is not None:
                    geometry.need(terminal_hashes == report['final_trainable_hashes'], 'Unique final264 unchanged after saving')
                    geometry.checked(report['final_checkpoint'])
                    geometry.checked(report['final_checkpoint_sidecar'])
                report.update(frozen_after=after, frozen_exact=True, cleanup_frozen=True, all_gradients_None=True,
                    flags_callables_restored=True, files_unchanged=True, RNG_unchanged=True,
                    terminal_trainable_hashes=terminal_hashes)
            except BaseException as error:
                report.update(completed=False, cleanup_error=type(error).__name__+': '+str(error))
            try:
                runtime.close()
                report['runtime_closed'] = True
            except BaseException as error:
                report.update(completed=False, runtime_close_error=type(error).__name__+': '+str(error))
        if not report['completed'] and torch is not None and named:
            try:
                partial = out/'partial_trainable_NOT_RESUMABLE.pt'
                torch.save(dict(schema='train66_delta_film032_failure_only_v1', plan=plan_ref,
                    updates=report['updates'], microsteps=report['microsteps'], resumable=False,
                    interface=INTERFACE, motion_sidecars=motion_bindings(plan),
                    trainable_state={name: parameter.detach().cpu().clone() for name, parameter in named.items()}), partial)
                report['failure_only_weights'] = geometry.binding(partial)
            except BaseException as error:
                report['artifact_error'] = type(error).__name__+': '+str(error)
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--motion-manifest', type=Path)
    parser.add_argument('--motion-manifest-sha')
    parser.add_argument('--motion-terminal', type=Path)
    parser.add_argument('--motion-terminal-sha')
    parser.add_argument('--freeze-plan', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--root-reviewed-bounded-full-distribution-trial', action='store_true')
    args = parser.parse_args()
    geometry.need(not (args.execute and args.freeze_plan), 'Metadata freeze and model execution are separate root actions')
    if args.execute:
        geometry.need(args.plan and args.plan_sha and args.out and args.root_authorized_source_sha,
            'Explicit reviewed frozen032 plan/source/output required')
        report, reference = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha,
            root_reviewed_bounded_full_distribution_trial=args.root_reviewed_bounded_full_distribution_trial)
        print(json.dumps(dict(completed=report['completed'], terminal=reference, actual_UNet=report['actual_UNet'],
            microsteps=report['microsteps'], backwards=report['backwards'], updates=report['updates'])))
        return 0 if report['completed'] else 1
    result = dict(prepared_only=True, source=geometry.binding(__file__), interface=INTERFACE,
        recipe=RECIPE, budget=BUDGET, comparison025_plan=BASE025,
        future_input_required='Genuine completed031 TRAIN66 manifest/terminal and TRAIN-only normalization',
        future_run_inputs_read=False, models_loaded=False, torch_imported='torch' in sys.modules,
        automatic_training=False, automatic_followup=False, test_or_val_used=False)
    if args.freeze_plan:
        geometry.need(args.motion_manifest and args.motion_manifest_sha and args.motion_terminal and args.motion_terminal_sha,
            'Actual complete031 TRAIN manifest/terminal and exact hashes required; no placeholder references')
        plan = expected_plan(dict(path=str(args.motion_manifest), sha256=args.motion_manifest_sha),
            dict(path=str(args.motion_terminal), sha256=args.motion_terminal_sha))
        out = geometry.path_for(args.freeze_plan)
        geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new032 plan output')
        out.mkdir()
        geometry.save_new(out/'plan.json', plan)
        result.update(plan=geometry.binding(out/'plan.json'), future_run_inputs_read=True)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
