"""Prepared-only single-TRAIN005 FiLM capacity trial from the same clean G0.

Only standard own-Xprime weighted epsilon + .1 raw-G0 reference is trained.
256 private timestep/noise draws, accumulation1, 256 updates, 512 UNet calls.
The original TRAIN66 normalization is retained, never refitted to one case.
Default reads this source only: no Torch, future-run metadata, model or remote.
Metadata freeze and root-only GPU execution remain separate explicit actions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry
from . import train66_delta_film032 as base032
from . import train66_region_sft025 as teacher025
from . import train66_standard_sft020 as standard020

ROOT, NS, need = geometry.ROOT, geometry.NS, geometry.need
SCHEMA = 'train005_film_capacity054_plan_v1'
TERMINAL = 'train005_film_capacity054_actual_terminal_v1'
CHECKPOINT = 'train005_film_capacity054_checkpoint_v1'
CID, BID = 'LP32_005', 'B01'
PREFIX = 'LP005_film_capacity054_'
BASE032 = dict(path='outputs/course/clfa_direction_sft_v1/LP66_delta_film032_plan001/plan.json',
    sha256='848627ce9341936d40859e586cf650b73c7b45821929f96a94e187a8516eae68')
BASE_SOURCE_SHA = '45b8f087b5037069f73f747b0d1579ed5d5b1c5d6b36148248188b5f599ef7a6'
PREVIOUS050_SOURCE = dict(path='course/clfa_direction_sft_v1/train66_teacher_absolute050.py',
    sha256='fa4f3de020ca0a4143bad11365bfb8853133beda04c417c4888aa5864212b823')
PREVIOUS050_TERMINAL = dict(path='outputs/course/clfa_direction_sft_v1/LP66_teacher_absolute050_train001/terminal_report.json',
    sha256='5c6a6cf3254dd139f900c75183665896bf112c603b99588a0f5f31848cd9a9a3')
PREVIOUS050_FINAL_SHA = '3d10cce25a5cce23930d59617ca8d2471c2d045e3aa36d92387da0dbad72dc1d'
INTERFACE = base032.INTERFACE
RECIPE = dict(candidate_id=CID, b_id=BID, split='train', microsteps=256, AdamW_updates=256,
    accumulation=1, timestep='IID discrete uniform0..999, private Python Random stream',
    noise='New unique054 seed per micro; private CPU Torch Generator, no global noise draw',
    loss='own_teacher_region_weighted_epsilon_MSE + .1*same_weight_raw_G0_prediction_MSE',
    anchor_coefficient=.1, motion_film_learning_rate=1e-3, native_LoRA_learning_rate=1e-4,
    betas=[.9, .999], eps=1e-8, weight_decay=0., gradient_clip_norm=1., precision='FP32',
    fresh_G0=True, failed_parent_loaded=False, auxiliary_loss=False, decoded_loss=False,
    single_TRAIN_capacity_only=True, condition_causality_claimed=False, generalization_claimed=False,
    TRAIN66_normalization_reused=True, singleton_normalization_refit=False,
    selected_checkpoint='Only final256; no intermediate selection', automatic_extension=False)
BUDGET = dict(microsteps=256, AdamW_updates=256, accumulation=1, raw_G0_UNet=256,
    trainable_G_UNet=256, total_UNet=512, backwards=256, qX_sample_calls=256,
    new_noise_draws=256, E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0,
    images=0, sampling_steps=0, independent_preflight_calls=0, final_checkpoints=1,
    TRAIN_sources=1, VAL=0, test64=0)


def seed_for(*parts):
    value = '|'.join(('LP005_film_capacity054', *map(str, parts))).encode('utf8')
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big') & ((1 << 63)-1)


def schedule_for():
    times = random.Random(seed_for('timesteps'))
    schedule = [dict(microstep=i, candidate_id=CID, timestep=times.randrange(1000),
        noise_seed=seed_for('noise', i, CID)) for i in range(1, 257)]
    need(len(schedule) == 256 and len({r['noise_seed'] for r in schedule}) == 256
        and all(0 <= r['timestep'] < 1000 for r in schedule), 'Exactly256 private054 timestep/noise draws')
    return schedule


def expected_plan():
    """Explicit metadata action only; no score chain or parent-weight loading."""
    need(geometry.binding(base032.__file__)['sha256'] == BASE_SOURCE_SHA, 'Frozen032 helper source required')
    base = base032.validate_plan(BASE032)
    previous = geometry.read(PREVIOUS050_TERMINAL)
    need(previous['schema'] == 'train66_teacher_absolute050_actual_terminal_v1'
        and previous['completed'] is True and previous['source'] == geometry.checked(PREVIOUS050_SOURCE)
        and previous['updates'] == 528 and previous['final_checkpoint']['sha256'] == PREVIOUS050_FINAL_SHA,
        'Only completed050 fixed metadata; its weights and scores are never loaded')
    select = lambda name: [r for r in base[name] if r['candidate_id'] == CID]
    records, motions, regions = select('records'), select('motion_records'), select('region_records')
    need(len(records) == len(motions) == len(regions) == 1
        and records[0]['b_id'] == motions[0]['b_id'] == BID
        and records[0]['split'] == motions[0]['split'] == regions[0]['split'] == 'train'
        and regions[0]['teacher'] == records[0]['teacher']
        and motions[0]['normalization'] == base['motion_normalization'], 'Only existing TRAIN005/B01/own teacher/condition/region')
    inherited = ('E_manifest', 'E_terminal', 'formal_teacher_manifest', 'native_cache_manifest',
        'teacher_cache', 'original_initialization_reference', 'frozen_base_fingerprint', 'assets_plan',
        'comparison020_plan', 'comparison025_plan', 'region_manifest', 'region_terminal', 'loss_weighting',
        'post_review_region_exclusions', 'expected_LoRA_initial_hashes', 'motion_manifest',
        'motion_terminal', 'motion_normalization')
    plan = {key: base[key] for key in inherited}
    code = dict(base['code'])
    code['course/clfa_direction_sft_v1/train66_delta_film032.py'] = geometry.binding(base032.__file__)
    code['course/clfa_direction_sft_v1/train005_film_capacity054.py'] = geometry.binding(__file__)
    code[PREVIOUS050_SOURCE['path']] = geometry.checked(PREVIOUS050_SOURCE)
    plan.update(schema=SCHEMA, frozen=True, source=geometry.binding(__file__), code=code,
        comparison032_plan=BASE032, completed050_metadata=PREVIOUS050_TERMINAL,
        previous_metadata_is_not_parent_weights=True, records=records, motion_records=motions,
        region_records=regions, B_records={BID: base['B_records'][BID]},
        effective_region_exclusions={CID: base['effective_region_exclusions'].get(CID, {})},
        effective_mask_receipts={CID: base['effective_mask_receipts'][CID]},
        interface=INTERFACE, recipe=RECIPE, budget=BUDGET, schedule=schedule_for(),
        candidate_ids=[CID], scope='Single known TRAIN005 capacity trial, not validation or E-control proof',
        normalization_scope='Reuse frozen031 TRAIN66 statistics unchanged; no one-case refit',
        teacher_cache_container='Existing shared cache is deserialized; only005 target is selected for G training',
        teacher_latent_role='Only own q(Xprime,t,noise) target; never an inference condition',
        E63_to_G=False, legacy_DECA_E63_to_G=False, numerical_LP_delta_to_G=True,
        old_heatmaps_to_G=False, A_RGB_to_G=False, fresh_G0=True, failed_parent_loaded=False,
        auxiliary_loss=False, decoded_attribute_loss=False, test_or_val_used=False,
        selected_checkpoint='Only final256', automatic_training=False, automatic_followup=False,
        quality_improvement_claimed=False, semantic_success_claimed=False,
        condition_causality_claimed=False, generalization_claimed=False)
    return plan


def validate_plan(reference):
    plan = geometry.read(reference)
    need(plan == expected_plan(), 'Frozen054 single-case data/normalization/code/schedule/recipe changed')
    return plan


def hashes(named): return base032.hashes(named)
def motion_bindings(plan): return base032.motion_bindings(plan)


def checkpoint_metadata(final_ref, plan_ref, plan, trainable_hashes):
    return dict(checkpoint=final_ref, plan=plan_ref, updates=256, microsteps=256, backwards=256,
        trainable_hashes=trainable_hashes, interface=INTERFACE, motion_sidecars=motion_bindings(plan),
        candidate_ids=[CID], single_TRAIN_capacity_only=True, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False)


def validate_counts(report):
    need(report['microsteps'] == report['backwards'] == report['backward_attempts']
        == report['new_noise_draws'] == report['qX_sample_calls'] == report['updates'] == 256
        and report['actual_UNet'] == 512 and report['raw_G0_UNet'] == report['trainable_G_UNet'] == 256
        and report['per_source_exposures'] == {CID: 256} and report['per_B_exposures'] == {BID: 256}
        and report['VAE_encodes'] == report['VAE_decodes'] == report['E_extractions']
        == report['M_forwards'] == report['images'] == report['sampling_steps'] == 0,
        'Exact054 single005256 updates/512 top-level UNet/no auxiliary or model extras')


def validate_training(terminal_ref, final_ref, plan_ref):
    report, plan = geometry.read(terminal_ref), validate_plan(plan_ref)
    geometry.checked(final_ref)
    validate_counts(report)
    need(report['schema'] == TERMINAL and report['completed'] is True and report['source'] == plan['source']
        and report['plan'] == plan_ref and report['final_checkpoint'] == final_ref
        and report['interface'] == INTERFACE and report['motion_sidecars'] == motion_bindings(plan)
        and report['candidate_ids'] == [CID] and report['single_TRAIN_capacity_only'] is True
        and report['fresh_G0'] is True and report['failed_parent_loaded'] is False
        and report['initial_FiLM_all_zero'] is True and report['original_LoRA_initialization_exact'] is True
        and report['first_gradient_gate_passed'] is True and report['fresh_zero_checks']
        == [dict(microstep=1, candidate_id=CID, b_id=BID, exact=True)]
        and report['first_gradients']['FiLM_norm'] > 0. and report['first_gradients']['LoRA_norm'] > 0.
        and all(v > 0. for v in report['first_gradients']['per_head_norm'].values())
        and report['total_trainable_tensors'] == 264 and report['total_trainable_parameters'] == 1280512
        and len(report['final_trainable_hashes']) == 264
        and report['final_trainable_hashes'] == report['terminal_trainable_hashes']
        and set(report['region_weights']) == {CID} and set(report['actual_condition_hashes']) == {CID}
        and set(report['target_latent_hashes']) == {CID}
        and all(report.get(k) is True for k in ('frozen_exact', 'cleanup_frozen', 'all_gradients_None',
            'flags_callables_restored', 'files_unchanged', 'RNG_unchanged', 'runtime_closed', 'final_clear_reload_verified'))
        and report['test_or_val_used'] is False and report['automatic_followup'] is False
        and not any(k in report for k in ('error', 'cleanup_error', 'runtime_close_error', 'artifact_error')),
        'Only genuine completed054 TRAIN005 final256 with264 tensors and actual closure')
    need(geometry.path_for(final_ref['path']).name == 'final.pt'
        and geometry.path_for(final_ref['path']).parent == geometry.path_for(terminal_ref['path']).parent,
        'Actual054 final/terminal directory')
    need(geometry.checked(report['final_checkpoint_sidecar']) == geometry.binding(str(geometry.path_for(final_ref['path']))+'.json')
        and geometry.read(report['final_checkpoint_sidecar']) == checkpoint_metadata(final_ref, plan_ref, plan,
            report['final_trainable_hashes']), 'Exact054 final sidecar')
    return report


def load_checkpoint(runtime, named, final_ref, plan_ref, trained):
    plan = validate_plan(plan_ref)
    base032.assert_scope(runtime, named)
    need(trained['schema'] == TERMINAL and trained['completed'] is True
        and trained['final_checkpoint'] == final_ref and trained['plan'] == plan_ref
        and trained['candidate_ids'] == [CID] and trained['motion_sidecars'] == motion_bindings(plan),
        'Actual054 completed single005 final binding')
    geometry.checked(final_ref)
    geometry.checked(trained['final_checkpoint_sidecar'])
    value = runtime.torch.load(geometry.path_for(final_ref['path']), map_location='cpu', weights_only=True)
    need(set(value) == {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state',
        'clean_G0', 'failed_parent', 'interface', 'motion_sidecars', 'candidate_ids', 'single_TRAIN_capacity_only',
        'quality_improvement_claimed', 'semantic_success_claimed', 'condition_causality_claimed',
        'generalization_claimed', 'automatic_resume_allowed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == value['microsteps'] == value['backwards'] == 256
        and value['clean_G0'] is True and value['failed_parent'] is False and value['interface'] == INTERFACE
        and value['motion_sidecars'] == motion_bindings(plan) and value['candidate_ids'] == [CID]
        and value['single_TRAIN_capacity_only'] is True
        and all(value[k] is False for k in ('quality_improvement_claimed', 'semantic_success_claimed',
            'condition_causality_claimed', 'generalization_claimed', 'automatic_resume_allowed'))
        and set(value['trainable_state']) == set(named), 'Strict new054 final schema/264 tensor whitelist; no parent loading')
    saved_hashes = hashes(value['trainable_state'])
    need(saved_hashes == trained['final_trainable_hashes'] and geometry.read(trained['final_checkpoint_sidecar'])
        == checkpoint_metadata(final_ref, plan_ref, plan, saved_hashes), 'Exact054264 tensor hashes and sidecar')
    with runtime.torch.no_grad():
        for name, parameter in named.items():
            tensor = value['trainable_state'][name]
            need(tensor.shape == parameter.shape and tensor.dtype == parameter.dtype and tensor.device.type == 'cpu'
                and bool(tensor.isfinite().all()), 'Finite exact054 CPU tensor')
            parameter.copy_(tensor.to(parameter.device))
            parameter.grad = None
    need(hashes(named) == saved_hashes, 'All264054 final tensors strict reload byte-exactly')
    base032.assert_scope(runtime, named)


def load_target(runtime, plan):
    """The existing cache container includes66; select and retain only005."""
    from .runtime import tensor_sha
    cache = runtime.torch.load(geometry.path_for(geometry.checked(plan['teacher_cache'])['path']),
        map_location='cpu', weights_only=True)
    matches = [r for r in cache['cached'] if r['candidate_id'] == CID]
    need(len(matches) == 1 and plan['records'][0]['candidate_id'] == CID, 'Exactly one cached005 target selected')
    old, row = matches[0], plan['records'][0]
    target = old['teacher_latent']
    need(old['sample_id'] == row['sample_id'] and target.shape == (1, 4, 64, 64)
        and target.dtype == runtime.torch.float32 and target.device.type == 'cpu'
        and bool(target.isfinite().all()) and tensor_sha(target) == row['teacher_latent_sha256'],
        'Actual005 finite cached teacher latent must match frozen032 receipt')
    return target.detach().clone()


def checked_files(plan):
    base032.checked_files(plan)
    geometry.checked(BASE032)
    geometry.checked(PREVIOUS050_TERMINAL)
    row = plan['records'][0]
    for ref in (row['teacher'], row['native_B_receipt'], plan['region_records'][0]['teacher_receipt'],
                plan['motion_records'][0]['source_receipt']):
        geometry.checked(ref)


def runtime_flags(torch):
    return dict(grad_enabled=torch.is_grad_enabled(), deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        num_threads=torch.get_num_threads())


def execute(plan_ref, output, *, root_authorized_source_sha, root_reviewed_single005_capacity):
    need(root_reviewed_single005_capacity is True
        and root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact054 single005 authorization')
    protected = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'PYTORCH_CUDA_ALLOC_CONF')}
    need(protected == dict(CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'), 'Original rootGPU0 Guard and three environment variables')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    need(out.parent == NS.resolve() and out.name.startswith(PREFIX) and not out.exists(), 'Exclusive new054 run; no restart/overwrite')
    out.mkdir()
    report = dict(schema=TERMINAL, source=plan['source'], plan=plan_ref, completed=False,
        interface=INTERFACE, comparison032_plan=BASE032, completed050_metadata=PREVIOUS050_TERMINAL,
        motion_sidecars=motion_bindings(plan), loss_weighting=plan['loss_weighting'], candidate_ids=[CID],
        single_TRAIN_capacity_only=True, pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        updates=0, microsteps=0, backwards=0, backward_attempts=0, actual_UNet=0,
        raw_G0_UNet=0, trainable_G_UNet=0, qX_sample_calls=0, new_noise_draws=0,
        E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0, images=0, sampling_steps=0,
        fresh_G0=True, failed_parent_loaded=False, optimizer_created=False, test_or_val_used=False,
        auxiliary_loss=False, automatic_followup=False, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False,
        clipped_updates=0, maximum_preclip_norm=0., fresh_zero_checks=[],
        per_source_exposures={CID: 0}, per_B_exposures={BID: 0},
        forward_film_site_entries=0, checkpoint_replay_film_site_entries=0,
        online_losses_are_not_final_matched_state_or_image_scores=True)
    geometry.save_new(out/'execution_plan.json', dict(report))
    runtime, named, torch, before, initial_scope = None, {}, None, None, None
    initial_hashes, rng_cpu, rng_cuda, flags_before = None, None, None, None
    handles = []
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
        base032.assert_scope(runtime, named)
        initial_hashes, initial_scope = hashes(named), base032.scope(runtime, named)
        need({n: h for n, h in initial_hashes.items() if n.startswith('lora_native.')} == plan['expected_LoRA_initial_hashes']
            and all(int(p.detach().count_nonzero()) == 0 for n, p in named.items() if n.startswith('film.')),
            'Same256 native-LoRA initialization and eight zero FiLM tensors; no trained parent')
        with runtime.guard.work('capacity054_frozen_before', gpu_compute=False):
            before = helpers.fingerprint(runtime, named)
        need(before == plan['frozen_base_fingerprint'], 'Same clean original SD2 base fingerprint')
        report.update(initial_trainable_hashes=initial_hashes, original_LoRA_initialization_exact=True,
            initial_FiLM_all_zero=True, frozen_before=before, total_trainable_tensors=264, total_trainable_parameters=1280512)

        def forbid_vae(kind):
            def forbidden(module, args):
                report[kind] += 1
                raise ValueError('054 uses existing caches only; VAE forwards forbidden')
            return forbidden

        handles.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        handles.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        target = load_target(runtime, plan)
        target_hash = tensor_sha(target)
        prepared = standard020.load_prepared_B(runtime, plan['B_records'][BID])
        condition = torch.from_numpy(motion031.load_condition(plan['motion_records'][0],
            normalization_ref=plan['motion_normalization'])).to(runtime.empty.device).detach()
        need(condition.shape == (1, 63) and condition.dtype == torch.float32 and not condition.requires_grad
            and bool(condition.isfinite().all()), 'Only005 finite detached existing TRAIN66-normalized condition')
        condition_hash = tensor_sha(condition)
        weights, receipts = teacher025.load_region_weights(torch, plan, runtime.empty.device)
        need(set(weights) == set(receipts) == {CID}, 'Only own005 existing teacher-region allocation')
        weight_hash = tensor_sha(weights[CID])
        report.update(region_weights=receipts, actual_condition_hashes={CID: condition_hash},
            target_latent_hashes={CID: target_hash})
        optimizer = torch.optim.AdamW([
            dict(params=[p for n, p in named.items() if n.startswith('film.')], lr=1e-3),
            dict(params=[p for n, p in named.items() if n.startswith('lora_native.')], lr=1e-4)],
            betas=(.9, .999), eps=1e-8, weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        report['optimizer_created'] = True
        flags_before = runtime_flags(torch)
        rng_cpu, rng_cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
        for item in plan['schedule']:
            micro = item['microstep']
            with runtime.guard.work('capacity054_micro_'+str(micro)):
                noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(item['noise_seed']),
                    dtype=torch.float32).to(runtime.empty.device)
                report['new_noise_draws'] += 1
                timestep = torch.tensor([item['timestep']], device=runtime.empty.device, dtype=torch.long)
                with torch.no_grad():
                    state = runtime.model.q_sample(target.to(runtime.empty.device), timestep, noise=noise).detach()
                    report['qX_sample_calls'] += 1
                    raw = runtime.predict(prepared, condition, state, timestep, weights_on=False).detach()
                report['raw_G0_UNet'] += 1
                predicted = runtime.predict(prepared, condition, state, timestep, weights_on=True)
                report['trainable_G_UNet'] += 1
                audit = runtime.last_prediction_audit
                need(audit['status'] == 'completed' and audit['forward_film_site_trace_count'] == 4
                    and audit['actual_condition_sha256'] == condition_hash and audit['state_sha256'] == tensor_sha(state)
                    and audit['B_concat_sha256'] == tensor_sha(prepared['B_concat'])
                    and audit['empty_text_sha256'] == tensor_sha(runtime.empty), 'Exact005 E/state/B/context at four FiLM sites')
                if micro == 1:
                    need(report['updates'] == 0 and torch.equal(raw, predicted), 'First054 fresh-zero actual prediction equals G0')
                    report['fresh_zero_checks'].append(dict(microstep=1, candidate_id=CID, b_id=BID, exact=True))
                epsilon = teacher025.weighted_mse(predicted-noise, weights[CID])
                anchor = teacher025.weighted_mse(predicted-raw, weights[CID])
                loss = epsilon+.1*anchor
                need(loss.requires_grad and bool(loss.isfinite()), 'Finite connected054 standard region epsilon+.1rawG0')
                report['backward_attempts'] += 1
                loss.backward()
                report['backwards'] += 1
                report['microsteps'] += 1
                gradients = base032.gradient_summary(named)
                if micro == 1:
                    need(gradients['FiLM_norm'] > 0. and gradients['LoRA_norm'] > 0.
                        and all(v > 0. for v in gradients['per_head_norm'].values())
                        and hashes(named) == initial_hashes, 'First micro finite allocated264 gradients and nonzero FiLM/LoRA/head groups')
                    report.update(first_gradient_gate_passed=True, first_gradients=gradients,
                        individual_zero_LoRA_A_gradients_allowed=True)
                    torch.save(dict(plan=plan_ref, schedule=item, target_latent=target,
                        condition=condition.cpu(), state=state.cpu(), noise=noise.cpu(), timestep=timestep.cpu(),
                        raw=raw.cpu(), predicted=predicted.detach().cpu(), gradients=gradients), out/'first_micro_evidence.pt')
                    report['first_micro_evidence'] = geometry.binding(out/'first_micro_evidence.pt')
                report['per_source_exposures'][CID] += 1
                report['per_B_exposures'][BID] += 1
                report['forward_film_site_entries'] += audit['forward_film_site_trace_count']
                report['checkpoint_replay_film_site_entries'] += max(0, len(audit['film_site_traces'])-audit['forward_film_site_trace_count'])
                entry = dict(item, b_id=BID, epsilon_MSE=float(epsilon.detach()), anchor_MSE=float(anchor.detach()),
                    loss=float(loss.detach()), unweighted_epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                    unweighted_anchor_MSE=float((predicted.detach()-raw).square().mean()),
                    state_sha256=tensor_sha(state), noise_sha256=tensor_sha(noise), condition_sha256=condition_hash,
                    FiLM_gradients={k: v for k, v in gradients.items() if k != 'per_tensor'}, region_weight=receipts[CID])
                norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()), 1.))
                need(math.isfinite(norm), 'Finite054 preclip gradient norm')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                report['updates'] += 1
                report['clipped_updates'] += int(norm > 1.)
                report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'], norm)
                entry.update(updates=report['updates'], preclip_norm=norm)
                need(base032.scope(runtime, named) == initial_scope, 'Original054264 scope/flags/callables restored after micro')
                del predicted, raw, loss, epsilon, anchor, state, noise
            with (out/'training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
            print(json.dumps(dict(microstep=micro, updates=report['updates'], loss=entry['loss'])), flush=True)
        report['actual_UNet'] = runtime.unet_calls
        validate_counts(report)
        final_hashes, final = hashes(named), out/'final.pt'
        torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=256, microsteps=256, backwards=256,
            trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}, clean_G0=True, failed_parent=False,
            interface=INTERFACE, motion_sidecars=motion_bindings(plan), candidate_ids=[CID], single_TRAIN_capacity_only=True,
            quality_improvement_claimed=False, semantic_success_claimed=False, condition_causality_claimed=False,
            generalization_claimed=False, automatic_resume_allowed=False), final)
        final_ref = geometry.binding(final)
        geometry.save_new(str(final)+'.json', checkpoint_metadata(final_ref, plan_ref, plan, final_hashes))
        report.update(completed=True, final_checkpoint=final_ref, final_checkpoint_sidecar=geometry.binding(str(final)+'.json'),
            final_trainable_hashes=final_hashes,
            changed_FiLM_tensors=sum(initial_hashes[n] != h for n, h in final_hashes.items() if n.startswith('film.')),
            changed_LoRA_tensors=sum(initial_hashes[n] != h for n, h in final_hashes.items() if n.startswith('lora_native.')))
        with torch.no_grad():
            for p in named.values():
                p.zero_()
                p.grad = None
        need(all(int(p.count_nonzero()) == 0 for p in named.values()), 'All264 actually cleared before054 strict reload')
        load_checkpoint(runtime, named, final_ref, plan_ref, report)
        need(hashes(named) == final_hashes, 'Actual054 final save/clear/reload byte-exact')
        report['final_clear_reload_verified'] = True
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in reversed(handles):
            handle.remove()
        report['VAE_forbidden_hooks_removed'] = True
        if runtime is not None:
            report['actual_UNet'] = runtime.unet_calls
            try:
                if named:
                    pending = {n: p.grad.detach().cpu().clone() for n, p in named.items() if p.grad is not None}
                    if pending:
                        torch.save(pending, out/'pending_gradients_at_termination.pt')
                        report['pending_gradients_at_termination'] = geometry.binding(out/'pending_gradients_at_termination.pt')
                    for p in named.values():
                        p.grad = None
                base032.assert_scope(runtime, named)
                need(initial_scope is not None and base032.scope(runtime, named) == initial_scope, 'Original054 scope closure')
                with runtime.guard.work('capacity054_frozen_after', gpu_compute=False):
                    after = helpers.fingerprint(runtime, named)
                need(before == after == plan['frozen_base_fingerprint'] and all(p.grad is None for p in runtime.model.parameters()),
                    'Frozen originalSD2/VAE/text and all gradients cleared')
                need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                    and torch.equal(rng_cuda, torch.cuda.get_rng_state(0)), 'Only private scheduled054 noise consumed')
                need(runtime_flags(torch) == flags_before and {k: os.environ.get(k) for k in protected} == protected,
                    'Original runtime precision/determinism/thread flags and three protected variables unchanged')
                need(tensor_sha(condition) == condition_hash and tensor_sha(target) == target_hash
                    and tensor_sha(weights[CID]) == weight_hash, 'Own005 detached E/teacher/weight caches unchanged')
                checked_files(plan)
                terminal_hashes = hashes(named)
                if report.get('final_trainable_hashes') is not None:
                    need(terminal_hashes == report['final_trainable_hashes'], 'Saved054 final264 exact after reload/closure')
                    geometry.checked(report['final_checkpoint'])
                    geometry.checked(report['final_checkpoint_sidecar'])
                report.update(frozen_after=after, frozen_exact=True, cleanup_frozen=True, all_gradients_None=True,
                    flags_callables_restored=True, files_unchanged=True, RNG_unchanged=True, terminal_trainable_hashes=terminal_hashes)
            except BaseException as error:
                report.update(completed=False, cleanup_error=type(error).__name__+': '+str(error), cleanup_traceback=traceback.format_exc())
            try:
                runtime.close()
                need(runtime.memory.restored, 'Original VAE memory wrapper restored')
                report['runtime_closed'] = True
            except BaseException as error:
                report.update(completed=False, runtime_close_error=type(error).__name__+': '+str(error))
        if not report['completed'] and torch is not None and named:
            try:
                partial = out/'partial_trainable_NOT_RESUMABLE.pt'
                torch.save(dict(schema='train005_film_capacity054_failure_only_v1', plan=plan_ref,
                    updates=report['updates'], microsteps=report['microsteps'], resumable=False, interface=INTERFACE,
                    motion_sidecars=motion_bindings(plan), candidate_ids=[CID], single_TRAIN_capacity_only=True,
                    trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}), partial)
                report['failure_only_weights'] = geometry.binding(partial)
            except BaseException as error:
                report['artifact_error'] = type(error).__name__+': '+str(error)
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan', type=Path)
    parser.add_argument('--root-reviewed-single005-capacity', action='store_true')
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    need(not (args.execute and args.freeze_plan), '054 metadata freeze and model execute are separate root actions')
    if args.execute:
        need(all((args.plan, args.plan_sha, args.out, args.root_authorized_source_sha)), 'Explicit054 frozen plan/source/output')
        report, ref = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha,
            root_reviewed_single005_capacity=args.root_reviewed_single005_capacity)
        print(json.dumps(dict(completed=report['completed'], terminal=ref, actual_UNet=report['actual_UNet'],
            microsteps=report['microsteps'], backwards=report['backwards'], updates=report['updates'])))
        return 0 if report['completed'] else 1
    need(args.plan is None and args.plan_sha is None and args.out is None, 'Default/freeze do not accept model run arguments')
    result = dict(prepared_only=True, source=geometry.binding(__file__), interface=INTERFACE,
        recipe=RECIPE, budget=BUDGET, comparison032_plan=BASE032, candidate_ids=[CID],
        future_run_inputs_read=False, torch_imported='torch' in sys.modules, models_loaded=False,
        plan_frozen=False, automatic_training=False, automatic_followup=False)
    if args.freeze_plan:
        need(args.root_reviewed_single005_capacity is True
            and args.root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact054 source before freeze')
        plan = expected_plan()
        path = geometry.path_for(args.freeze_plan)
        need(path.parent.parent == NS.resolve() and path.name == 'plan.json'
            and path.parent.name.startswith(PREFIX) and not path.parent.exists(), 'Exclusive new054 plan.json directory')
        path.parent.mkdir()
        geometry.save_new(path, plan)
        result.update(plan=geometry.binding(path), plan_frozen=True, future_run_inputs_read=True)
    need('torch' not in sys.modules, 'Default/CPU metadata054 must never import Torch or a model')
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
