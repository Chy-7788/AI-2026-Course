"""Teacher-own region SFT025: same020 schedule,1056 micro/528 updates.

Only explicit root execution after actual024 teacher-region extraction loads G.
The only training change is the same mean-normalized own-teacher mouth/eye
allocation on both epsilon and .1 raw-G0 anchor. Fresh original G0, 66 inputs,
frozen E, 278 tensors, all1056 shuffle/t/noise draws, optimizer and budget
are inherited from the actual frozen020 plan. No decoded auxiliary/model.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

from .hidden_time_gate018 import trainer as gate018
from .lp_spatial_condition006 import prepare as geometry
from . import train66_standard_sft020 as standard020
from . import train66_teacher_regions024 as regions024

ROOT = geometry.ROOT
NS = geometry.NS
SCHEMA = 'train66_region_sft025_plan_v1'
TERMINAL = 'train66_region_sft025_terminal_v1'
CHECKPOINT = 'train66_region_sft025_checkpoint_v1'
BASE_PLAN = dict(path='outputs/course/clfa_direction_sft_v1/LP66_standard_sft020_plan001/plan.json',
    sha256='cc7050090ee56a5379c19999a9ca8263613edcd128400e741af6ac6d799ff4ed')
BASE_SOURCE_SHA = 'dbcb31456d4078d5330cbe84a6b50b23586c735350692d2907712a0e4726f15b'
FORMAL = dict(path='outputs/course/clfa_direction_sft_v1/LP66_teacher_assembly001/formal_teacher_manifest.json',
    sha256='f42df222bb8f2312709250ffe76f522c45afa8dea3fbd9eba67d7202306cae86')
NATIVE = dict(path='outputs/course/clfa_direction_sft_v1/native_protocol_LP66_finite_SFT001/prepared_cache_manifest.json',
    sha256='2b6078dbb079c65cb1374178cd6a6f6d8dc90846cbbdf03129fe50c56616d5ea')
RUNTIME_SHA = '5ec0fc8d2eb1e02f4af6419d11e23c4ab7a9e355f9d530797cef907088eb5810'
ADAPTER_SHA = '39e5e2cd503286ff93ea8fb8736e4a04a3be01bdba114534517bd09794b7a1fe'
RECIPE = dict(epochs=16, microsteps=1056, accumulation=2, AdamW_updates=528,
    batch_size=1, shuffle='Each epoch is a private deterministic uniform permutation of all66 sources',
    timestep='IID discrete uniform0..999, private stream independent of shuffle',
    noise='One private CPU torch.Generator per unique scheduled noise seed; no global RNG draw',
    spatial_and_gate_learning_rate=1e-3, native_LoRA_learning_rate=1e-4,
    betas=[.9, .999], eps=1e-8, weight_decay=0., gradient_clip_norm=1.,
    anchor_coefficient=.1, loss='own_teacher_region_weighted_epsilon_MSE + .1*same_weight_raw_G0_prediction_MSE',
    normalized_backward='loss/2 per micro; one clip/AdamW after two backwards',
    full_latent_uniform=False, decoded_loss=False, mouth_ROI=True, eye_ROI=True, conditional_delta_weight=False,
    fresh_G0=True, failed_parent_loaded=False, seed=20261030)
BUDGET = dict(microsteps=1056, backwards=1056, backward_attempts=1056, AdamW_updates=528,
    raw_G0_UNet=1056, trainable_G_UNet=1056, total_UNet=2112, extra_preflight_UNet=0,
    new_noise_draws=1056, E_extractions=0, VAE_encodes=0, VAE_decodes=0,
    images=0, sampling_steps=0, VAL=0, test=0, final_checkpoints=1)


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, ('SFT020', *parts))).encode()).digest()[:8], 'big') % (2**63-1)


def schedule_for(records):
    ids = [r['candidate_id'] for r in records]
    times = random.Random(seed_for('time'))
    schedule = []
    for epoch in range(1, 17):
        order = list(ids)
        random.Random(seed_for('shuffle', epoch)).shuffle(order)
        for cid in order:
            micro = len(schedule)+1
            schedule.append(dict(microstep=micro, epoch=epoch, candidate_id=cid,
                timestep=times.randrange(1000), noise_seed=seed_for('noise', micro, cid)))
    geometry.need(len(schedule) == 1056 and Counter(r['candidate_id'] for r in schedule) == {cid: 16 for cid in ids}
        and len({r['noise_seed'] for r in schedule}) == 1056, 'Exactly16 balanced permutations and unique independent noise seeds')
    return schedule


def expected_plan(E_manifest_ref, E_terminal_ref, region_manifest_ref=None, region_terminal_ref=None, region_exclusions_ref=None):
    geometry.need(region_manifest_ref is not None and region_terminal_ref is not None,
        'Explicit genuine completed024 region manifest/terminal required; no default discovery')
    geometry.need(geometry.binding(standard020.__file__)['sha256'] == BASE_SOURCE_SHA, 'Unchanged historical020 source')
    base = standard020.validate_plan(BASE_PLAN)
    geometry.need(geometry.checked(E_manifest_ref) == geometry.checked(base['E_manifest'])
        and geometry.checked(E_terminal_ref) == geometry.checked(base['E_terminal']), 'Exactly the same actual019 E artifacts as020')
    regions = regions024.validate_manifest(region_manifest_ref, region_terminal_ref)
    by_id = {r['candidate_id']: r for r in regions['records']}
    geometry.need(set(by_id) == {r['candidate_id'] for r in base['records']}
        and any(r['union_pixels'] > 0 for r in regions['records']), 'All66 retained; at least one real nonbaseline allocation')
    for row in base['records']:
        region = by_id[row['candidate_id']]
        geometry.need(region['teacher'] == row['teacher'] and region['sample_id'] == row['sample_id'], 'Own actual teacher region, never A/B coordinates')
    changed = {'loss', 'full_latent_uniform', 'mouth_ROI', 'eye_ROI'}
    geometry.need({k: v for k, v in RECIPE.items() if k not in changed}
        == {k: v for k, v in base['recipe'].items() if k not in changed}
        and BUDGET == base['budget'] and schedule_for(base['records']) == base['schedule'],
        'Only supervision allocation may change; original optimizer/budget/all1056 scheduled draws exact')
    code = dict(base['code'])
    code['course/clfa_direction_sft_v1/train66_teacher_regions024.py'] = geometry.binding(regions024.__file__)
    code['course/clfa_direction_sft_v1/train66_region_sft025.py'] = geometry.binding(__file__)
    plan = dict(base)
    effective_exclusions = regions024.exclusions_for(region_exclusions_ref, base['records'])
    plan.update(schema=SCHEMA, source=geometry.binding(__file__), code=code, recipe=RECIPE,
        comparison020_plan=geometry.checked(BASE_PLAN), region_manifest=region_manifest_ref,
        region_terminal=region_terminal_ref, region_records=regions['records'], loss_weighting=regions024.POLICY,
        post_review_region_exclusions=region_exclusions_ref, effective_region_exclusions=effective_exclusions,
        identical020_schedule=True, only_training_change='Own-teacher union mouth/eye allocation on epsilon and .1 rawG0 anchor',
        teacher_regions_at_inference=False, decoded_attribute_loss=False)
    masks = effective_masks(plan)
    geometry.need(any(v.any() for v in masks.values()), 'At least one actual region remains after root exclusions')
    plan['effective_mask_receipts'] = {cid: dict(array=geometry.array_receipts({'union': mask})['union'],
        union_pixels=int(mask.sum()), raw_weight_mean=1.+3.*int(mask.sum())/4096.,
        status='weighted' if mask.any() else 'baseline_only') for cid, mask in masks.items()}
    return plan


def validate_plan(ref):
    plan = geometry.read(ref)
    geometry.need(plan == expected_plan(plan['E_manifest'], plan['E_terminal'], plan['region_manifest'], plan['region_terminal'],
        plan['post_review_region_exclusions']),
        'Frozen025 own-teacher masks or historical020 data/interface/recipe/schedule changed')
    return plan


def effective_masks(plan):
    """CPU-only post-review exclusions use saved own-teacher regions, no redetection."""
    import numpy as np
    result = {}
    for row in plan['region_records']:
        cid = row['candidate_id']
        exclusions = plan['effective_region_exclusions'].get(cid, {})
        with np.load(geometry.path_for(geometry.checked(row['arrays'])['path']), allow_pickle=False) as saved:
            regions = [np.zeros((64, 64), dtype=np.uint8) if name in exclusions else saved[name].copy()
                       for name in regions024.TOPOLOGY]
        mask = np.maximum.reduce(regions)
        geometry.need(mask.shape == (64, 64) and mask.dtype == np.uint8 and bool(np.isin(mask, (0, 1)).all()),
            'Only actual binary own-teacher masks or explicit zero exclusions')
        result[cid] = mask
    return result


def load_region_weights(torch, plan, device):
    from .runtime import tensor_sha
    masks = effective_masks(plan)
    weights, receipts = {}, {}
    for cid, mask in masks.items():
        union = torch.from_numpy(mask.copy()).reshape(1, 1, 64, 64).to(device=device, dtype=torch.float32)
        raw = (1.+3.*union).detach()
        expected = plan['effective_mask_receipts'][cid]
        geometry.need(int(union.sum()) == expected['union_pixels'] and float(raw.mean()) == expected['raw_weight_mean'],
            'Exact frozen root-reviewed mask and raw allocation mean')
        weights[cid] = raw
        receipts[cid] = dict(raw_weight_sha256=tensor_sha(raw), raw_weight_mean=float(raw.mean()),
            union_pixels=expected['union_pixels'], status=expected['status'], same_weight_for_epsilon_and_anchor=True)
    return weights, receipts


def weighted_mse(error, raw_weight):
    return (raw_weight*error.square()).mean()/raw_weight.mean()


def check_cpu():
    """Synthetic allocation/derivative and exact schedule checks, no models/data."""
    import numpy as np
    geometry.need('torch' not in sys.modules and 'mediapipe' not in sys.modules, 'No model framework needed for CPU algebra')
    mask = np.zeros((1, 1, 64, 64), dtype=np.float64)
    mask[:, :, 25:30, 20:34] = 1.
    raw = 1.+3.*mask
    error = np.ones((1, 4, 64, 64), dtype=np.float64)
    geometry.need(float(np.mean(raw*error**2)/np.mean(raw)) == 1., 'Constant error scale preserved')
    # Analytic derivative of the same weighted quadratic; no trainable network.
    derivative = 2.*raw*error/(error.size*np.mean(raw))
    geometry.need(float(derivative[0, 0, 25, 20]/derivative[0, 0, 0, 0]) == 4., 'Exact four-to-one local allocation')
    baseline = np.ones_like(raw)
    probe = np.arange(error.size, dtype=np.float64).reshape(error.shape)/error.size
    geometry.need(float(np.mean(baseline*probe**2)/baseline.mean()) == float(np.mean(probe**2)), 'Baseline-only equals uniform MSE')
    eps, reference = .7, -.2
    optimum = (eps+.1*reference)/1.1
    geometry.need(abs((optimum-eps)+.1*(optimum-reference)) < 1e-15, 'Same-weight anchor optimum unchanged')
    records = [dict(candidate_id='synthetic_'+str(i)) for i in range(66)]
    geometry.need(schedule_for(records) == standard020.schedule_for(records), 'Historical SFT020 seed prefix and all1056 schedule items exact')
    geometry.need(BUDGET == standard020.BUDGET and geometry.binding(standard020.__file__)['sha256'] == BASE_SOURCE_SHA,
        'No source/budget drift from020')
    return dict(passed=True, models_loaded=False, torch_imported=False, mediapipe_imported=False,
        actual_teacher_reads=0, updates=0, torch_autograd_executed=False,
        checked=['mean-normalized-allocation', 'four-to-one-local-analytic-gradient', 'uniform-fallback',
                 'same-weight-anchor-optimum', 'exact020-1056-item-synthetic-schedule', 'unchanged020-source-and-budget'])


def load_targets(runtime, plan):
    """Select only verified targets; old E63/B_concat fields never enter G."""
    from .runtime import tensor_sha
    cache = runtime.torch.load(geometry.path_for(plan['teacher_cache']['path']), map_location='cpu', weights_only=True)
    rows = {r['candidate_id']: r for r in cache['cached']}
    geometry.need(len(rows) == 66 and set(rows) == {r['candidate_id'] for r in plan['records']}, 'Exact66 cached target IDs')
    result = {}
    for row in plan['records']:
        old = rows[row['candidate_id']]
        target = old['teacher_latent']
        geometry.need(old['sample_id'] == row['sample_id'] and target.shape == (1, 4, 64, 64)
            and target.dtype == runtime.torch.float32 and target.device.type == 'cpu'
            and bool(target.isfinite().all()) and tensor_sha(target) == row['teacher_latent_sha256'],
            'Actual finite target latent must match accepted teacher receipt')
        result[row['candidate_id']] = target.detach().clone()
    del rows, cache
    return result


def load_prepared_B(runtime, record):
    # Same cached fields as branch_probe001.load_B; no new VAE/parser/E call.
    from .runtime import tensor_sha
    receipt = geometry.read(record['native_B_receipt'])
    ref = geometry.checked(record['native_B_condition'])
    value = runtime.torch.load(geometry.path_for(ref['path']), map_location='cpu', weights_only=True)
    shapes = dict(B=(1, 3, 512, 512), B_concat=(1, 5, 64, 64), B_latent=(1, 4, 64, 64), mask=(1, 1, 512, 512))
    geometry.need(set(value) == set(shapes) | {'rng_after_Blatent'}
        and all(tuple(value[k].shape) == shape and value[k].dtype == runtime.torch.float32
            and value[k].device.type == 'cpu' and bool(value[k].isfinite().all()) for k, shape in shapes.items())
        and set(value['rng_after_Blatent']) == {'cpu', 'cuda'}
        and all(v.dtype == runtime.torch.uint8 and v.ndim == 1 and v.device.type == 'cpu'
            for v in value['rng_after_Blatent'].values())
        and all(tensor_sha(value[k]) == receipt[field] for k, field in (
            ('B_concat', 'B_concat_sha256'), ('B_latent', 'B_latent_sha256'), ('mask', 'mask_sha256'))),
        'Exact own-B cached context tensors/RNG and native receipt')
    value['original_conditioning'] = ref
    return value


def validate_training(terminal_ref, final_ref, plan_ref):
    value = geometry.read(terminal_ref)
    plan = geometry.read(plan_ref)
    geometry.checked(final_ref)
    geometry.need(value['schema'] == TERMINAL and value['completed'] is True
        and value['plan'] == plan_ref and value['final_checkpoint'] == final_ref
        and plan['schema'] == SCHEMA and plan['frozen'] is True
        and value['source'] == plan['source'] == geometry.binding(__file__)
        and value['actual_UNet'] == 2112 and value['microsteps'] == value['backwards'] == value['backward_attempts'] == 1056
        and value['updates'] == 528 and value['new_noise_draws'] == 1056
        and value['fresh_G0'] is True and value['failed_parent_loaded'] is False
        and value['test_or_val_used'] is False and value['E63_to_G'] is False
        and value['first_gradient_gate_passed'] is True and len(value['fresh_zero_checks']) == 2
        and all(v is True for v in (value.get(k) for k in ('frozen_exact', 'cleanup_frozen', 'all_gradients_None',
            'flags_callables_restored', 'files_unchanged', 'RNG_unchanged', 'runtime_closed')))
        and value['final_trainable_hashes'] == value['terminal_trainable_hashes']
        and len(value['final_trainable_hashes']) == 278
        and all(v == 16 for v in value['per_source_exposures'].values())
        and len(value['per_source_exposures']) == 66 and value['per_B_exposures'] == {'B00': 560, 'B01': 496}
        and not any(k in value for k in ('error', 'cleanup_error', 'runtime_close_error', 'artifact_error'))
        and geometry.path_for(final_ref['path']).parent == geometry.path_for(terminal_ref['path']).parent
        and value['comparison020_plan'] == plan['comparison020_plan'] == BASE_PLAN
        and value['loss_weighting'] == plan['loss_weighting'] == regions024.POLICY
        and value['region_manifest'] == plan['region_manifest'] and value['region_terminal'] == plan['region_terminal']
        and set(value['region_weights']) == {r['candidate_id'] for r in plan['records']}
        and geometry.path_for(final_ref['path']).name == 'final.pt', 'Only genuine bounded025 final and completed exact closure')
    return value


def load_checkpoint(runtime, named, final_ref, plan_ref, trained):
    from .runtime import tensor_sha
    from .lp_spatial_condition006 import experiment
    geometry.checked(final_ref)
    value = runtime.torch.load(geometry.path_for(final_ref['path']), map_location='cpu', weights_only=True)
    geometry.need(set(value) == {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state', 'clean_G0',
        'failed_parent', 'gate_spec', 'quality_improvement_claimed', 'semantic_success_claimed', 'automatic_resume_allowed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == 528 and value['microsteps'] == value['backwards'] == 1056
        and value['clean_G0'] is True and value['failed_parent'] is False and value['gate_spec'] == gate018.GATE_SPEC
        and value['quality_improvement_claimed'] is False and value['semantic_success_claimed'] is False
        and value['automatic_resume_allowed'] is False and set(value['trainable_state']) == set(named) and len(named) == 278,
        'Strict025 final schema, never020/018/partial/intermediate weights')
    hashes = {n: tensor_sha(v) for n, v in value['trainable_state'].items()}
    geometry.need(hashes == trained['final_trainable_hashes']
        and geometry.read(geometry.binding(str(geometry.path_for(final_ref['path']))+'.json')) == dict(checkpoint=final_ref,
            plan=plan_ref, updates=528, microsteps=1056, backwards=1056, trainable_hashes=hashes,
            gate_spec=gate018.GATE_SPEC, quality_improvement_claimed=False, semantic_success_claimed=False),
        'All278 hashes and exact025 final sidecar')
    with runtime.torch.no_grad():
        for n, p in named.items():
            v = value['trainable_state'][n]
            geometry.need(v.shape == p.shape and v.dtype == p.dtype and bool(v.isfinite().all()), 'Exact finite025 trainable tensor')
            p.copy_(v.to(p.device))
            p.grad = None
    geometry.need(experiment.hashes(named) == hashes, 'Strict025 final load exact')
    runtime.check_frozen()


def execute(plan_ref, output, *, root_authorized_source_sha, root_reviewed_bounded_full_distribution_trial):
    geometry.need(root_reviewed_bounded_full_distribution_trial is True,
        'Root must separately authorize this bounded full-distribution SFT trial')
    geometry.need(root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root exact reviewed025 source authorization')
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'Root-only original GPU0/Guard environment')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new025 output; no restart/append')
    out.mkdir()
    report = dict(schema=TERMINAL, plan=plan_ref, source=plan['source'], completed=False, pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), updates=0, microsteps=0, backwards=0, backward_attempts=0,
        actual_UNet=0, raw_G0_UNet=0, trainable_G_UNet=0, new_noise_draws=0,
        E_extractions=0, VAE_encodes=0, VAE_decodes=0, images=0, sampling_steps=0,
        optimizer_created=False, fresh_G0=True, failed_parent_loaded=False, E63_to_G=False,
        comparison020_plan=plan['comparison020_plan'], loss_weighting=plan['loss_weighting'],
        region_manifest=plan['region_manifest'], region_terminal=plan['region_terminal'],
        post_review_region_exclusions=plan['post_review_region_exclusions'],
        legacy_E63_fields_discarded=True, test_or_val_used=False, automatic_followup=False,
        quality_improvement_claimed=False, clipped_updates=0, maximum_preclip_norm=0.,
        per_source_exposures={r['candidate_id']: 0 for r in plan['records']}, per_B_exposures={'B00': 0, 'B01': 0},
        fresh_zero_checks=[], gate_gradient_nonzero_observed=False, forward_spatial_site_entries=0,
        checkpoint_replay_spatial_site_entries=0, online_losses_are_not_final_matched_state_or_image_scores=True)
    geometry.save_new(out/'execution_plan.json', dict(report))
    runtime, named, before, initial_scope, torch = None, {}, None, None, None
    initial_hashes, optimizer, rng_cpu, rng_cuda = None, None, None, None
    handles, first_evidence = [], []
    started = time.monotonic()
    try:
        import torch as torch_module
        torch = torch_module
        from .hidden_time_gate018.runtime import Runtime
        from .hidden_time_gate018.adapter import gradient_summary
        from .lp_spatial_condition006 import experiment
        from . import training as helpers
        from .runtime import tensor_sha
        runtime = Runtime(out/'runtime', geometry.read(plan['assets_plan'])['assets'], load_farl=False)
        named = runtime.install_trainables(seed=20261030, expected_original_hashes=plan['expected_original_266_initial_hashes'])
        initial_hashes = experiment.hashes(named)
        initial_scope = gate018.scope(runtime, named)
        geometry.need(len(named) == 278 and sum(p.numel() for p in named.values()) == 966884
            and {n: h for n, h in initial_hashes.items() if not n.startswith('spatial.gates.')} == plan['expected_original_266_initial_hashes']
            and all(int(p.detach().count_nonzero()) == 0 for n, p in named.items() if n.startswith('spatial.gates.')),
            'Fresh original266 initialization plus12 all-zero gates; never018 final')
        with runtime.guard.work('SFT025_frozen_before', gpu_compute=False): before = helpers.fingerprint(runtime, named)
        geometry.need(before == plan['frozen_base_fingerprint'], 'Same original frozen SD2 base')
        report.update(initial_trainable_hashes=initial_hashes, original_266_initialization_exact=True,
            initial_gate_all_zero=True, frozen_before=before, total_trainable_tensors=278, total_trainable_parameters=966884)

        def forbid_vae(kind):
            def forbid(module, args):
                report[kind] += 1
                raise ValueError('025 permits cached teacher targets/B and detached spatial allocations only; VAE forward forbidden')
            return forbid

        handles.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        handles.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        targets = load_targets(runtime, plan)
        prepared = {bid: load_prepared_B(runtime, row) for bid, row in plan['B_records'].items()}
        maps = {r['candidate_id']: {s: torch.from_numpy(v).to(runtime.empty.device).detach()
            for s, v in geometry.load_condition(r['frozen_E_record']).items()} for r in plan['records']}
        region_weights, region_receipts = load_region_weights(torch, plan, runtime.empty.device)
        report['region_weights'] = region_receipts
        by_id = {r['candidate_id']: r for r in plan['records']}
        report['actual_map_hashes'] = {cid: {str(s): tensor_sha(v) for s, v in levels.items()} for cid, levels in maps.items()}
        optimizer = torch.optim.AdamW([
            dict(params=[p for n, p in named.items() if n.startswith('spatial.')], lr=1e-3),
            dict(params=[p for n, p in named.items() if n.startswith('lora_native.')], lr=1e-4)],
            betas=(.9, .999), eps=1e-8, weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        report['optimizer_created'] = True
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = torch.cuda.get_rng_state(0).clone()
        for item in plan['schedule']:
            cid, micro = item['candidate_id'], item['microstep']
            row = by_id[cid]
            with runtime.guard.work('SFT025_micro_'+str(micro)):
                noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(item['noise_seed']),
                                    dtype=torch.float32).to(runtime.empty.device)
                report['new_noise_draws'] += 1
                timestep = torch.tensor([item['timestep']], device=runtime.empty.device, dtype=torch.long)
                with torch.no_grad():
                    state = runtime.model.q_sample(targets[cid].to(runtime.empty.device), timestep, noise=noise).detach()
                    raw = runtime.predict(prepared[row['b_id']], maps[cid], state, timestep, weights_on=False).detach()
                report['raw_G0_UNet'] += 1
                predicted = runtime.predict(prepared[row['b_id']], maps[cid], state, timestep, weights_on=True)
                report['trainable_G_UNet'] += 1
                audit = runtime.last_prediction_audit
                forward_sites = audit['forward_spatial_site_trace_count']
                if micro <= 2:
                    geometry.need(report['updates'] == 0 and torch.equal(raw, predicted), 'Fresh-zero true predictions before first step')
                    report['fresh_zero_checks'].append(dict(microstep=micro, candidate_id=cid, b_id=row['b_id'], exact=True))
                    first_evidence.append(dict(schedule=item, target_latent=targets[cid], state=state.cpu(), noise=noise.cpu(),
                        timestep=timestep.cpu(), raw=raw.cpu(), predicted=predicted.detach().cpu()))
                raw_weight = region_weights[cid]
                epsilon = weighted_mse(predicted-noise, raw_weight)
                anchor = weighted_mse(predicted-raw, raw_weight)
                loss = epsilon+.1*anchor
                geometry.need(bool(loss.isfinite()) and loss.requires_grad, 'Finite connected region-weighted standard epsilon SFT objective')
                report['backward_attempts'] += 1
                (loss/2).backward()
                report['backwards'] += 1
                report['microsteps'] += 1
                gradients = experiment.gradients(named)
                gate_gradients = gradient_summary(named, gradients)
                report['gate_gradient_nonzero_observed'] |= gate_gradients['nonzero_tensors'] > 0
                report['per_source_exposures'][cid] += 1
                report['per_B_exposures'][row['b_id']] += 1
                report['forward_spatial_site_entries'] += forward_sites
                report['checkpoint_replay_spatial_site_entries'] += max(0, len(audit['spatial_site_traces'])-forward_sites)
                entry = dict(item, b_id=row['b_id'], updates=report['updates'], epsilon_MSE=float(epsilon.detach()),
                    anchor_MSE=float(anchor.detach()), loss=float(loss.detach()), state_sha256=tensor_sha(state),
                    noise_sha256=tensor_sha(noise), map_hashes=report['actual_map_hashes'][cid], gate_gradients=gate_gradients,
                    epsilon_MSE_reduction='region_weighted_mean_div_raw_weight_mean',
                    unweighted_epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                    unweighted_anchor_MSE=float((predicted.detach()-raw).square().mean()),
                    region_weight=region_receipts[cid])
                if micro % 2 == 0:
                    if micro == 2:
                        geometry.need(len(report['fresh_zero_checks']) == 2 and gradients['spatial_norm'] > 0
                            and gradients['LoRA_norm'] > 0 and gate_gradients['norm'] == 0.,
                            'Fresh two-zero predictions, finite nonzero original groups and expected initial zero gate gradient')
                        geometry.need(experiment.hashes(named) == initial_hashes, 'Backward has not changed initial parameters')
                        report.update(first_gradient_gate_passed=True, first_combined_gradients=gradients,
                            first_gate_gradient_zero_as_expected=True)
                        torch.save(dict(plan=plan_ref, records=first_evidence, gradients=gradients), out/'first_accumulation_evidence.pt')
                        report['first_accumulation_evidence'] = geometry.binding(out/'first_accumulation_evidence.pt')
                        first_evidence.clear()
                    norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()), 1.))
                    geometry.need(math.isfinite(norm), 'Finite combined preclip gradient')
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    report['updates'] += 1
                    report['clipped_updates'] += int(norm > 1.)
                    report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'], norm)
                    entry.update(updates=report['updates'], preclip_norm=norm, combined_gradients=gradients)
                geometry.need(gate018.scope(runtime, named) == initial_scope, 'Native flags/callables/278 scope restored')
                del predicted, raw, loss, epsilon, anchor, state, noise
            with (out/'training.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
            print(json.dumps(dict(microstep=micro, updates=report['updates'], epoch=item['epoch'], loss=entry['loss'])), flush=True)
        geometry.need(report['microsteps'] == report['backwards'] == report['backward_attempts'] == report['new_noise_draws'] == 1056
            and report['updates'] == 528 and runtime.unet_calls == 2112
            and report['raw_G0_UNet'] == report['trainable_G_UNet'] == 1056
            and all(v == 16 for v in report['per_source_exposures'].values())
            and report['per_B_exposures'] == {'B00': 560, 'B01': 496}
            and report['VAE_encodes'] == report['VAE_decodes'] == 0, 'Exact bounded16epoch budget/exposures; no extra model passes')
        final_hashes = experiment.hashes(named)
        final = out/'final.pt'
        torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=528, microsteps=1056, backwards=1056,
            trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}, clean_G0=True,
            failed_parent=False, gate_spec=gate018.GATE_SPEC, quality_improvement_claimed=False,
            semantic_success_claimed=False, automatic_resume_allowed=False), final)
        ref = geometry.binding(final)
        geometry.save_new(str(final)+'.json', dict(checkpoint=ref, plan=plan_ref, updates=528,
            microsteps=1056, backwards=1056, trainable_hashes=final_hashes, gate_spec=gate018.GATE_SPEC,
            quality_improvement_claimed=False, semantic_success_claimed=False))
        report.update(completed=True, final_checkpoint=ref, final_trainable_hashes=final_hashes,
            changed_original_spatial_tensors=sum(initial_hashes[n] != h for n, h in final_hashes.items()
                if n.startswith('spatial.') and not n.startswith('spatial.gates.')),
            changed_gate_tensors=sum(initial_hashes[n] != h for n, h in final_hashes.items() if n.startswith('spatial.gates.')),
            changed_LoRA_tensors=sum(initial_hashes[n] != h for n, h in final_hashes.items() if n.startswith('lora_native.')))
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in reversed(handles): handle.remove()
        if runtime is not None:
            report['actual_UNet'] = runtime.unet_calls
            try:
                if named:
                    for p in named.values(): p.grad = None
                runtime.check_frozen()
                geometry.need(initial_scope is not None and gate018.scope(runtime, named) == initial_scope, 'Original scope closure')
                with runtime.guard.work('SFT025_frozen_after', gpu_compute=False): after = helpers.fingerprint(runtime, named)
                geometry.need(before == after == plan['frozen_base_fingerprint']
                    and all(p.grad is None for p in runtime.model.parameters()), 'Same frozen base and gradNone')
                geometry.need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                    and torch.equal(rng_cuda, torch.cuda.get_rng_state(0)), 'Only private noise/schedule RNG may be consumed')
                for ref in (*plan['code'].values(), plan['E_manifest'], plan['E_terminal'], plan['teacher_cache'],
                    plan['comparison020_plan'], plan['region_manifest'], plan['region_terminal'],
                    *[r['arrays'] for r in plan['region_records']],
                    *[r['condition'] for r in (x['frozen_E_record'] for x in plan['records'])],
                    *[r['native_B_condition'] for r in plan['B_records'].values()]):
                    geometry.checked(ref)
                if plan['post_review_region_exclusions'] is not None:
                    geometry.checked(plan['post_review_region_exclusions'])
                terminal_hashes = experiment.hashes(named)
                if report.get('final_trainable_hashes') is not None:
                    geometry.need(terminal_hashes == report['final_trainable_hashes'], 'Unique final278 unchanged after save')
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
                torch.save(dict(schema='train66_region_sft025_failure_only_v1', plan=plan_ref,
                    updates=report['updates'], microsteps=report['microsteps'], resumable=False,
                    trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}), partial)
                report['failure_only_weights'] = geometry.binding(partial)
            except BaseException as error:
                report['artifact_error'] = type(error).__name__+': '+str(error)
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--E-manifest', type=Path)
    parser.add_argument('--E-manifest-sha')
    parser.add_argument('--E-terminal', type=Path)
    parser.add_argument('--E-terminal-sha')
    parser.add_argument('--region-manifest', type=Path)
    parser.add_argument('--region-manifest-sha')
    parser.add_argument('--region-terminal', type=Path)
    parser.add_argument('--region-terminal-sha')
    parser.add_argument('--region-exclusions', type=Path)
    parser.add_argument('--region-exclusions-sha')
    parser.add_argument('--check-cpu', action='store_true')
    parser.add_argument('--freeze-plan', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--root-reviewed-bounded-full-distribution-trial', action='store_true')
    args = parser.parse_args()
    geometry.need(not (args.execute and args.freeze_plan), 'Metadata freeze and model execution are separate explicit operations')
    geometry.need(not (args.check_cpu and (args.execute or args.freeze_plan)), 'Synthetic checks never freeze real inputs or execute models')
    if args.execute:
        geometry.need(args.plan and args.plan_sha and args.out and args.root_authorized_source_sha, 'Reviewed frozen plan/source/output')
        report, ref = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha,
            root_reviewed_bounded_full_distribution_trial=args.root_reviewed_bounded_full_distribution_trial)
        print(json.dumps(dict(completed=report['completed'], terminal=ref, actual_UNet=report['actual_UNet'],
            microsteps=report['microsteps'], backwards=report['backwards'], updates=report['updates'])))
        return 0 if report['completed'] else 1
    result = dict(prepared_only=True, source=geometry.binding(__file__), recipe=RECIPE, budget=BUDGET,
        comparison020_plan=BASE_PLAN, loss_weighting=regions024.POLICY,
        future_input_required='Explicit actual024 region manifest/terminal and same020 actual019 E; optional reviewed region exclusions',
        future_E_inputs_read=False, models_loaded=False, torch_imported='torch' in sys.modules,
        automatic_training=False, automatic_followup=False, test_or_val_used=False)
    if args.check_cpu: result['checks'] = check_cpu()
    if args.freeze_plan:
        geometry.need(args.E_manifest and args.E_manifest_sha and args.E_terminal and args.E_terminal_sha
            and args.region_manifest and args.region_manifest_sha and args.region_terminal and args.region_terminal_sha,
            'Genuine actual024 regions and unchanged019 E artifacts/hashes required, no placeholder refs')
        geometry.need(bool(args.region_exclusions) == bool(args.region_exclusions_sha), 'Both optional exclusions path/hash or neither')
        exclusions = dict(path=str(args.region_exclusions), sha256=args.region_exclusions_sha) if args.region_exclusions else None
        plan = expected_plan(dict(path=str(args.E_manifest), sha256=args.E_manifest_sha),
                             dict(path=str(args.E_terminal), sha256=args.E_terminal_sha),
                             dict(path=str(args.region_manifest), sha256=args.region_manifest_sha),
                             dict(path=str(args.region_terminal), sha256=args.region_terminal_sha), exclusions)
        out = geometry.path_for(args.freeze_plan)
        geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new025 plan output')
        out.mkdir()
        geometry.save_new(out/'plan.json', plan)
        result.update(plan=geometry.binding(out/'plan.json'), future_E_inputs_read=True)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
