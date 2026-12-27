"""Prepared-only eight-TRAIN motion-coverage trial from the same clean G0.

Own-Xprime region-weighted epsilon + .1 raw-G0 reference; no LPIPS/decoder/E.
Eight existing B01 teachers,128 exposures each,1024 updates,2048 UNet calls.
003/005 reuse their first128058 t/noise draws; six fixed private067 streams.
Original TRAIN66 normalization and264 FiLM/LoRA tensors, only final1024.
Coverage/exposure/total-budget trial, not a controlled loss-only ablation.
Default reads source only; root CPU freeze and GPU execution stay separate.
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
from . import train003005_film_capacity058 as base058

ROOT, NS, need = geometry.ROOT, geometry.NS, geometry.need
SCHEMA = 'train8_motion_coverage067_plan_v1'
TERMINAL = 'train8_motion_coverage067_actual_terminal_v1'
CHECKPOINT = 'train8_motion_coverage067_checkpoint_v1'
IDS = ('LP32_003', 'LP32_005', 'LP32_001', 'LP32_019', 'LP32_025', 'LP32_027', 'LPX128_023', 'LPX128_027')
BID = 'B01'
FIRST_ID = 'LP32_005'
ROUND_ORDER = (FIRST_ID, 'LP32_003', *IDS[2:])
PREFIX = 'LP8_motion_coverage067_'
BASE032 = dict(path='outputs/course/clfa_direction_sft_v1/LP66_delta_film032_plan001/plan.json',
    sha256='848627ce9341936d40859e586cf650b73c7b45821929f96a94e187a8516eae68')
BASE_SOURCE_SHA = '45b8f087b5037069f73f747b0d1579ed5d5b1c5d6b36148248188b5f599ef7a6'
SCHEDULE058_SOURCE = dict(path='course/clfa_direction_sft_v1/train003005_film_capacity058.py',
    sha256='b3e20ebedb328b42ffb8b6c4f28268da609a1f2e12073d2cd55f510793940fd9')
SCHEDULE058_PLAN = dict(path='outputs/course/clfa_direction_sft_v1/LP003005_film_capacity058_plan001/plan.json',
    sha256='866bbc44a3ff3cd1da7af2334ddb6ccbd3e8564ff45adc9a594a2328dcb403ab')
SHORTLIST = dict(path='tmp/existing66_teacher8_CANDIDATES_ONLY001.json',
    sha256='d03ca052263db9d4b9790a6cf4f169800562656dfe3ec8a2892f907fa8c8e4cd')
ROOT_IMAGE_REVIEW = dict(path='tmp/root_existing66_teacher8_actual_review001.json',
    sha256='783904cf55a022ce69a426cbf4fb9a7c1585bfc3f64e2eed23a86c6a027a06c7')
INTERFACE = base032.INTERFACE
RECIPE = dict(candidate_ids=list(IDS), b_id=BID, split='train', exposures_each=128, microsteps=1024, AdamW_updates=1024,
    accumulation=1, timestep='003/005 exact first128058 draws; six067 private discrete uniform0..999 streams',
    noise='003/005 exact first128058 seeds; six067 fixed namespace seeds; private CPU Torch Generator, no global draw',
    ordering=list(ROUND_ORDER), balanced_rounds=128,
    loss='own_teacher_region_weighted_epsilon_MSE + .1*same_weight_raw_G0_prediction_MSE',
    anchor_coefficient=.1, motion_film_learning_rate=1e-3, native_LoRA_learning_rate=1e-4,
    betas=[.9, .999], eps=1e-8, weight_decay=0., gradient_clip_norm=1., precision='FP32',
    fresh_G0=True, failed_parent_loaded=False, auxiliary_loss=False, decoded_loss=False,
    eight_TRAIN_coverage_trial=True, controlled_loss_only_ablation=False,
    condition_causality_claimed=False, generalization_claimed=False,
    TRAIN66_normalization_reused=True, eight_case_normalization_refit=False,
    selected_checkpoint='Only final1024; no intermediate selection', automatic_extension=False)
BUDGET = dict(microsteps=1024, AdamW_updates=1024, accumulation=1, raw_G0_UNet=1024,
    trainable_G_UNet=1024, total_UNet=2048, backwards=1024, qX_sample_calls=1024,
    new_noise_draws=1024, E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0,
    images=0, sampling_steps=0, independent_preflight_calls=0, final_checkpoints=1,
    TRAIN_sources=8, exposures_each=128, VAL=0, test64=0)


def seed_for(*parts):
    value = '|'.join(('LP8_motion_coverage067', *map(str, parts))).encode('utf8')
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big') & ((1 << 63)-1)


def schedule_for():
    previous = base058.schedule_for()
    reused = {cid: [r for r in previous if r['candidate_id'] == cid][:128] for cid in IDS[:2]}
    streams = {cid: random.Random(seed_for('timesteps', cid)) for cid in IDS[2:]}
    schedule = []
    for exposure in range(1, 129):
        for cid in ROUND_ORDER:
            old = reused[cid][exposure-1] if cid in reused else None
            schedule.append(dict(microstep=len(schedule)+1, candidate_id=cid, source_exposure=exposure,
                timestep=old['timestep'] if old is not None else streams[cid].randrange(1000),
                noise_seed=old['noise_seed'] if old is not None else seed_for('noise', cid, exposure),
                reused058_schedule=old is not None))
    need(len(schedule) == len({r['noise_seed'] for r in schedule}) == 1024
        and all(0 <= r['timestep'] < 1000 and r['microstep'] == i+1
            and r['candidate_id'] == ROUND_ORDER[i % 8] and r['source_exposure'] == i//8+1
            for i, r in enumerate(schedule))
        and all(sum(r['candidate_id'] == cid for r in schedule) == 128 for cid in IDS)
        and all([(r['timestep'], r['noise_seed']) for r in schedule if r['candidate_id'] == cid]
            == [(r['timestep'], r['noise_seed']) for r in reused[cid]] for cid in IDS[:2]),
        'Fixed128 balanced rounds/1024 draws; both old first128058 schedules exact; all seeds distinct')
    return schedule


def adopted_candidates(base, records, motions):
    """CPU freeze adopts eight reviewed candidates; no additional user-approval step."""
    shortlist, review = geometry.read(SHORTLIST), geometry.read(ROOT_IMAGE_REVIEW)
    need(shortlist['schema'] == 'existing66_teacher8_CANDIDATES_ONLY_v1'
        and tuple(r['candidate_id'] for r in shortlist['records']) == IDS
        # The shortlist cites a local byte-exact copy; BASE032 already validates the server original.
        and shortlist['existing032_plan']['sha256'] == BASE032['sha256']
        and shortlist['existing66_manifest']['sha256'] == base['formal_teacher_manifest']['sha256']
        and review['shortlist'] == SHORTLIST and review['reviewer'] == dict(kind='AI', id='/root')
        and review['human_labels'] is False and review['formal_training_manifest'] is False
        and review['native512_supplementary_originals_actually_viewed'] == 12
        and review['shared_B01_actually_viewed'] is True and review['retained003005_also_viewed_this_turn'] is True
        and tuple(r['candidate_id'] for r in review['records']) == IDS[2:],
        'Exact actual shortlist/root original-image observation; CPU freeze adopts selected records for this trial')
    formal = geometry.read(base['formal_teacher_manifest'])
    original = {r['candidate_id']: r for r in formal['records']}
    supplemental = {r['candidate_id']: r for r in review['records']}
    for row, motion, selected in zip(records, motions, shortlist['records']):
        cid = row['candidate_id']; old = original[cid]; source = old['Arow']['source']
        need(all(selected[k] == row[k] for k in ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id'))
            and geometry.checked(selected['Xprime']) == geometry.checked(row['teacher'])
            and geometry.checked(selected['B']) == geometry.checked(old['Brow']['image'])
            and geometry.checked(selected['A']) == geometry.checked(dict(path=source['image_path'], sha256=source['image_sha256']))
            and selected['current_LP63_condition'] == motion['condition']
            and selected['source_LP_condition'] == motion['source_condition']
            == row['frozen_E_record']['condition']
            and selected['normalization'] == base['motion_normalization']
            and selected['native_B_receipt'] == row['native_B_receipt']
            and selected['teacher_latent_sha256'] == row['teacher_latent_sha256'],
            'Own existing A/B/Xprime/031 condition/019 receipt/latent, with no B rebinding')
        if cid in supplemental:
            observed = supplemental[cid]
            need(observed['actually_viewed_A_and_Xprime'] is True
                and all(observed['images'][role]['sha256'] == selected[role]['sha256'] for role in ('A', 'Xprime', 'B')),
                'Actual root view binds each supplemental original SHA; no invented quality verdict')
    return dict(shortlist=SHORTLIST, root_actual_image_review=ROOT_IMAGE_REVIEW,
        root_CPU_freeze_adopts_existing8_for_this_bounded_training=True,
        original_shortlist_unchanged=True, human_quality_labels=False,
        existing_softness_occlusion_and_action_magnitude_limits_retained=True)


def expected_plan():
    """Explicit CPU-only metadata action; no scores, model or parent weights."""
    need(geometry.binding(base032.__file__)['sha256'] == BASE_SOURCE_SHA, 'Frozen032 helper source required')
    base = base032.validate_plan(BASE032)
    need(geometry.binding(base058.__file__) == geometry.checked(SCHEDULE058_SOURCE), 'Frozen058 schedule/helper source required')
    old058 = geometry.read(SCHEDULE058_PLAN)
    need(old058['schema'] == base058.SCHEMA and old058['source'] == geometry.checked(SCHEDULE058_SOURCE)
        and old058['schedule'] == base058.schedule_for() and old058['recipe'] == base058.RECIPE,
        'Exact frozen058 protocol/schedule, not058 parent weights')
    select = lambda name: [r for cid in IDS for r in base[name] if r['candidate_id'] == cid]
    records, motions, regions = select('records'), select('motion_records'), select('region_records')
    need(tuple(r['candidate_id'] for r in records) == tuple(r['candidate_id'] for r in motions)
        == tuple(r['candidate_id'] for r in regions) == IDS
        and len({r['sample_id'] for r in records}) == len({r['group_id'] for r in records}) == 8
        and all(r['b_id'] == m['b_id'] == BID and r['split'] == m['split'] == region['split'] == 'train'
            and region['sample_id'] == r['sample_id'] and region['teacher'] == r['teacher']
            and m['normalization'] == base['motion_normalization'] for r, m, region in zip(records, motions, regions))
        and records[:2] == old058['records'] and motions[:2] == old058['motion_records']
        and regions[:2] == old058['region_records'] and base['B_records'][BID] == old058['B_records'][BID]
        and base['motion_normalization'] == old058['motion_normalization'],
        'Only eight distinct existing TRAIN teachers/own motion+region/sharedB01/originalTRAIN66 normalization')
    adoption = adopted_candidates(base, records, motions)
    inherited = ('E_manifest', 'E_terminal', 'formal_teacher_manifest', 'native_cache_manifest',
        'teacher_cache', 'original_initialization_reference', 'frozen_base_fingerprint', 'assets_plan',
        'comparison020_plan', 'comparison025_plan', 'region_manifest', 'region_terminal', 'loss_weighting',
        'post_review_region_exclusions', 'expected_LoRA_initial_hashes', 'motion_manifest',
        'motion_terminal', 'motion_normalization')
    plan = {key: base[key] for key in inherited}
    code = dict(old058['code'])
    need(all(code[k] == v for k, v in base['code'].items()), 'All original032 dependencies retained')
    code['course/clfa_direction_sft_v1/train8_motion_coverage067.py'] = geometry.binding(__file__)
    for reference in code.values(): geometry.checked(reference)
    plan.update(schema=SCHEMA, frozen=True, source=geometry.binding(__file__), code=code,
        comparison032_plan=BASE032, schedule058_plan=SCHEDULE058_PLAN, schedule058_source=SCHEDULE058_SOURCE,
        candidate_adoption=adoption, actual_bounded_TRAIN_records=8,
        previous_metadata_is_not_parent_weights=True, records=records, motion_records=motions,
        region_records=regions, B_records={BID: base['B_records'][BID]},
        effective_region_exclusions={cid: base['effective_region_exclusions'].get(cid, {}) for cid in IDS},
        effective_mask_receipts={cid: base['effective_mask_receipts'][cid] for cid in IDS},
        interface=INTERFACE, recipe=RECIPE, budget=BUDGET, schedule=schedule_for(),
        candidate_ids=list(IDS), scope='Eight known TRAIN actions: coverage/capacity trial, not a controlled loss-only ablation',
        normalization_scope='Reuse frozen031 TRAIN66 statistics unchanged; no eight-case refit',
        teacher_cache_container='Existing66 container deserialized; only selected8 own targets retained for training',
        teacher_latent_role='Only own q(Xprime,t,noise) target; never an inference condition',
        E63_to_G=False, legacy_DECA_E63_to_G=False, numerical_LP_delta_to_G=True,
        old_heatmaps_to_G=False, A_RGB_to_G=False, fresh_G0=True, failed_parent_loaded=False,
        auxiliary_loss=False, decoded_attribute_loss=False, test_or_val_used=False,
        selected_checkpoint='Only final1024', automatic_training=False, automatic_followup=False,
        quality_improvement_claimed=False, semantic_success_claimed=False,
        controlled_loss_only_ablation=False, condition_causality_claimed=False, generalization_claimed=False)
    return plan


def validate_plan(reference):
    plan = geometry.read(reference)
    need(plan == expected_plan(), 'Frozen067 eight-case data/normalization/code/schedule/recipe changed')
    return plan


def hashes(named): return base032.hashes(named)
def motion_bindings(plan): return base032.motion_bindings(plan)


def checkpoint_metadata(final_ref, plan_ref, plan, trainable_hashes):
    return dict(checkpoint=final_ref, plan=plan_ref, updates=1024, microsteps=1024, backwards=1024,
        trainable_hashes=trainable_hashes, interface=INTERFACE, motion_sidecars=motion_bindings(plan),
        candidate_ids=list(IDS), eight_TRAIN_coverage_trial=True, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False)


def validate_counts(report):
    need(report['microsteps'] == report['backwards'] == report['backward_attempts']
        == report['new_noise_draws'] == report['qX_sample_calls'] == report['updates'] == 1024
        and report['actual_UNet'] == 2048 and report['raw_G0_UNet'] == report['trainable_G_UNet'] == 1024
        and report['per_source_exposures'] == {cid: 128 for cid in IDS} and report['per_B_exposures'] == {BID: 1024}
        and report['VAE_encodes'] == report['VAE_decodes'] == report['E_extractions']
        == report['M_forwards'] == report['images'] == report['sampling_steps'] == 0,
        'Exact067 eight-source128each/1024 updates/2048 top-level UNet/no auxiliary or model extras')


def validate_training(terminal_ref, final_ref, plan_ref):
    report, plan = geometry.read(terminal_ref), validate_plan(plan_ref)
    geometry.checked(final_ref)
    validate_counts(report)
    need(report['schema'] == TERMINAL and report['completed'] is True and report['source'] == plan['source']
        and report['plan'] == plan_ref and report['final_checkpoint'] == final_ref
        and report['interface'] == INTERFACE and report['motion_sidecars'] == motion_bindings(plan)
        and report['candidate_ids'] == list(IDS) and report['eight_TRAIN_coverage_trial'] is True
        and report['candidate_adoption'] == plan['candidate_adoption'] and report['controlled_loss_only_ablation'] is False
        and report['fresh_G0'] is True and report['failed_parent_loaded'] is False
        and report['initial_FiLM_all_zero'] is True and report['original_LoRA_initialization_exact'] is True
        and report['first_gradient_gate_passed'] is True and report['fresh_zero_checks']
        == [dict(microstep=1, candidate_id=FIRST_ID, b_id=BID, exact=True)]
        and report['first_gradients']['FiLM_norm'] > 0. and report['first_gradients']['LoRA_norm'] > 0.
        and all(v > 0. for v in report['first_gradients']['per_head_norm'].values())
        and report['total_trainable_tensors'] == 264 and report['total_trainable_parameters'] == 1280512
        and len(report['final_trainable_hashes']) == 264
        and report['final_trainable_hashes'] == report['terminal_trainable_hashes']
        and set(report['region_weights']) == set(report['actual_condition_hashes']) == set(report['target_latent_hashes']) == set(IDS)
        and all(report.get(k) is True for k in ('frozen_exact', 'cleanup_frozen', 'all_gradients_None',
            'flags_callables_restored', 'files_unchanged', 'RNG_unchanged', 'runtime_closed', 'final_clear_reload_verified'))
        and report['test_or_val_used'] is False and report['automatic_followup'] is False
        and not any(k in report for k in ('error', 'cleanup_error', 'runtime_close_error', 'artifact_error')),
        'Only genuine completed067 eight-TRAIN final1024 with264 tensors and actual closure')
    need(geometry.path_for(final_ref['path']).name == 'final.pt'
        and geometry.path_for(final_ref['path']).parent == geometry.path_for(terminal_ref['path']).parent,
        'Actual067 final/terminal directory')
    need(geometry.checked(report['final_checkpoint_sidecar']) == geometry.binding(str(geometry.path_for(final_ref['path']))+'.json')
        and geometry.read(report['final_checkpoint_sidecar']) == checkpoint_metadata(final_ref, plan_ref, plan,
            report['final_trainable_hashes']), 'Exact067 final sidecar')
    return report


def load_checkpoint(runtime, named, final_ref, plan_ref, trained):
    plan = validate_plan(plan_ref)
    base032.assert_scope(runtime, named)
    need(trained['schema'] == TERMINAL and trained['completed'] is True
        and trained['final_checkpoint'] == final_ref and trained['plan'] == plan_ref
        and trained['candidate_ids'] == list(IDS) and trained['motion_sidecars'] == motion_bindings(plan),
        'Actual067 completed eight-action final binding')
    geometry.checked(final_ref)
    geometry.checked(trained['final_checkpoint_sidecar'])
    value = runtime.torch.load(geometry.path_for(final_ref['path']), map_location='cpu', weights_only=True)
    need(set(value) == {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state',
        'clean_G0', 'failed_parent', 'interface', 'motion_sidecars', 'candidate_ids', 'eight_TRAIN_coverage_trial',
        'quality_improvement_claimed', 'semantic_success_claimed', 'condition_causality_claimed',
        'generalization_claimed', 'automatic_resume_allowed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == value['microsteps'] == value['backwards'] == 1024
        and value['clean_G0'] is True and value['failed_parent'] is False and value['interface'] == INTERFACE
        and value['motion_sidecars'] == motion_bindings(plan) and value['candidate_ids'] == list(IDS)
        and value['eight_TRAIN_coverage_trial'] is True
        and all(value[k] is False for k in ('quality_improvement_claimed', 'semantic_success_claimed',
            'condition_causality_claimed', 'generalization_claimed', 'automatic_resume_allowed'))
        and set(value['trainable_state']) == set(named), 'Strict new067 final schema/264 tensor whitelist; no parent loading')
    saved_hashes = hashes(value['trainable_state'])
    need(saved_hashes == trained['final_trainable_hashes'] and geometry.read(trained['final_checkpoint_sidecar'])
        == checkpoint_metadata(final_ref, plan_ref, plan, saved_hashes), 'Exact067264 tensor hashes and sidecar')
    with runtime.torch.no_grad():
        for name, parameter in named.items():
            tensor = value['trainable_state'][name]
            need(tensor.shape == parameter.shape and tensor.dtype == parameter.dtype and tensor.device.type == 'cpu'
                and bool(tensor.isfinite().all()), 'Finite exact067 CPU tensor')
            parameter.copy_(tensor.to(parameter.device))
            parameter.grad = None
    need(hashes(named) == saved_hashes, 'All264067 final tensors strict reload byte-exactly')
    base032.assert_scope(runtime, named)


def load_targets(runtime, plan):
    """The existing cache container includes66; retain only the selected eight own targets."""
    from .runtime import tensor_sha
    cache = runtime.torch.load(geometry.path_for(geometry.checked(plan['teacher_cache'])['path']),
        map_location='cpu', weights_only=True)
    selected = [r for r in cache['cached'] if r['candidate_id'] in IDS]
    need(len(selected) == 8 and {r['candidate_id'] for r in selected} == set(IDS), 'Exactly eight own cached targets selected')
    by_id, targets = {r['candidate_id']: r for r in selected}, {}
    for row in plan['records']:
        cid = row['candidate_id']; old = by_id[cid]; target = old['teacher_latent']
        need(old['sample_id'] == row['sample_id'] and target.shape == (1, 4, 64, 64)
            and target.dtype == runtime.torch.float32 and target.device.type == 'cpu'
            and bool(target.isfinite().all()) and tensor_sha(target) == row['teacher_latent_sha256'],
            'Each actual finite teacher latent must match its own frozen032 receipt')
        targets[cid] = target.detach().clone()
    return targets


def checked_files(plan):
    base032.checked_files(plan)
    geometry.checked(BASE032)
    geometry.checked(SCHEDULE058_PLAN)
    geometry.checked(SCHEDULE058_SOURCE)
    geometry.checked(SHORTLIST)
    geometry.checked(ROOT_IMAGE_REVIEW)
    for row, region, motion in zip(plan['records'], plan['region_records'], plan['motion_records']):
        need(row['candidate_id'] == region['candidate_id'] == motion['candidate_id'], 'Own teacher/region/motion file binding')
        for ref in (row['teacher'], row['native_B_receipt'], region['teacher_receipt'], motion['source_receipt']):
            geometry.checked(ref)


def runtime_flags(torch):
    return dict(grad_enabled=torch.is_grad_enabled(), deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        num_threads=torch.get_num_threads())


def execute(plan_ref, output, *, root_authorized_source_sha, root_reviewed_eight_teacher_coverage):
    need(root_reviewed_eight_teacher_coverage is True
        and root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact067 eight-teacher coverage authorization')
    protected = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'PYTORCH_CUDA_ALLOC_CONF')}
    need(protected == dict(CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'), 'Original rootGPU0 Guard and three environment variables')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    need(out.parent == NS.resolve() and out.name.startswith(PREFIX) and not out.exists(), 'Exclusive new067 run; no restart/overwrite')
    out.mkdir()
    report = dict(schema=TERMINAL, source=plan['source'], plan=plan_ref, completed=False,
        interface=INTERFACE, comparison032_plan=BASE032, schedule058_plan=SCHEDULE058_PLAN,
        schedule058_source=SCHEDULE058_SOURCE, candidate_adoption=plan['candidate_adoption'],
        controlled_loss_only_ablation=False,
        motion_sidecars=motion_bindings(plan), loss_weighting=plan['loss_weighting'], candidate_ids=list(IDS),
        eight_TRAIN_coverage_trial=True, pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        updates=0, microsteps=0, backwards=0, backward_attempts=0, actual_UNet=0,
        raw_G0_UNet=0, trainable_G_UNet=0, qX_sample_calls=0, new_noise_draws=0,
        E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0, images=0, sampling_steps=0,
        fresh_G0=True, failed_parent_loaded=False, optimizer_created=False, test_or_val_used=False,
        auxiliary_loss=False, automatic_followup=False, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False,
        clipped_updates=0, maximum_preclip_norm=0., fresh_zero_checks=[],
        per_source_exposures={cid: 0 for cid in IDS}, per_B_exposures={BID: 0},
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
        with runtime.guard.work('capacity067_frozen_before', gpu_compute=False):
            before = helpers.fingerprint(runtime, named)
        need(before == plan['frozen_base_fingerprint'], 'Same clean original SD2 base fingerprint')
        report.update(initial_trainable_hashes=initial_hashes, original_LoRA_initialization_exact=True,
            initial_FiLM_all_zero=True, frozen_before=before, total_trainable_tensors=264, total_trainable_parameters=1280512)

        def forbid_vae(kind):
            def forbidden(module, args):
                report[kind] += 1
                raise ValueError('067 uses existing caches only; VAE forwards forbidden')
            return forbidden

        handles.append(runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_vae('VAE_encodes')))
        handles.append(runtime.model.first_stage_model.decoder.register_forward_pre_hook(forbid_vae('VAE_decodes')))
        targets = load_targets(runtime, plan)
        target_hashes = {cid: tensor_sha(targets[cid]) for cid in IDS}
        prepared = standard020.load_prepared_B(runtime, plan['B_records'][BID])
        conditions = {row['candidate_id']: torch.from_numpy(motion031.load_condition(row,
            normalization_ref=plan['motion_normalization'])).to(runtime.empty.device).detach()
            for row in plan['motion_records']}
        need(set(conditions) == set(IDS) and all(condition.shape == (1, 63) and condition.dtype == torch.float32
            and not condition.requires_grad and bool(condition.isfinite().all()) for condition in conditions.values()),
            'All eight finite detached own existing TRAIN66-normalized conditions')
        condition_hashes = {cid: tensor_sha(conditions[cid]) for cid in IDS}
        need(len(set(condition_hashes.values())) == 8, 'The eight existing TRAIN actions must supply distinct E conditions')
        weights, receipts = teacher025.load_region_weights(torch, plan, runtime.empty.device)
        need(set(weights) == set(receipts) == set(IDS), 'All eight own existing teacher-region allocations')
        weight_hashes = {cid: tensor_sha(weights[cid]) for cid in IDS}
        report.update(region_weights=receipts, actual_condition_hashes=condition_hashes,
            target_latent_hashes=target_hashes)
        optimizer = torch.optim.AdamW([
            dict(params=[p for n, p in named.items() if n.startswith('film.')], lr=1e-3),
            dict(params=[p for n, p in named.items() if n.startswith('lora_native.')], lr=1e-4)],
            betas=(.9, .999), eps=1e-8, weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        report['optimizer_created'] = True
        flags_before = runtime_flags(torch)
        rng_cpu, rng_cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
        for item in plan['schedule']:
            micro, cid = item['microstep'], item['candidate_id']
            target, condition, condition_hash = targets[cid], conditions[cid], condition_hashes[cid]
            with runtime.guard.work('capacity067_micro_'+str(micro)):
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
                    and audit['empty_text_sha256'] == tensor_sha(runtime.empty), 'Exact own E/state/sharedB/context at four FiLM sites')
                if micro == 1:
                    need(cid == FIRST_ID and report['updates'] == 0 and torch.equal(raw, predicted),
                        'First067005 fresh-zero actual prediction equals G0; micro2 is already updated')
                    report['fresh_zero_checks'].append(dict(microstep=1, candidate_id=cid, b_id=BID, exact=True))
                epsilon = teacher025.weighted_mse(predicted-noise, weights[cid])
                anchor = teacher025.weighted_mse(predicted-raw, weights[cid])
                loss = epsilon+.1*anchor
                need(loss.requires_grad and bool(loss.isfinite()), 'Finite connected067 standard region epsilon+.1rawG0')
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
                report['per_source_exposures'][cid] += 1
                report['per_B_exposures'][BID] += 1
                report['forward_film_site_entries'] += audit['forward_film_site_trace_count']
                report['checkpoint_replay_film_site_entries'] += max(0, len(audit['film_site_traces'])-audit['forward_film_site_trace_count'])
                entry = dict(item, b_id=BID, epsilon_MSE=float(epsilon.detach()), anchor_MSE=float(anchor.detach()),
                    loss=float(loss.detach()), unweighted_epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                    unweighted_anchor_MSE=float((predicted.detach()-raw).square().mean()),
                    state_sha256=tensor_sha(state), noise_sha256=tensor_sha(noise), condition_sha256=condition_hash,
                    FiLM_gradients={k: v for k, v in gradients.items() if k != 'per_tensor'}, region_weight=receipts[cid])
                norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()), 1.))
                need(math.isfinite(norm), 'Finite067 preclip gradient norm')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                report['updates'] += 1
                report['clipped_updates'] += int(norm > 1.)
                report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'], norm)
                entry.update(updates=report['updates'], preclip_norm=norm)
                need(base032.scope(runtime, named) == initial_scope, 'Original067264 scope/flags/callables restored after micro')
                del predicted, raw, loss, epsilon, anchor, state, noise
            with (out/'training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
            print(json.dumps(dict(microstep=micro, updates=report['updates'], loss=entry['loss'])), flush=True)
        report['actual_UNet'] = runtime.unet_calls
        validate_counts(report)
        final_hashes, final = hashes(named), out/'final.pt'
        torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=1024, microsteps=1024, backwards=1024,
            trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}, clean_G0=True, failed_parent=False,
            interface=INTERFACE, motion_sidecars=motion_bindings(plan), candidate_ids=list(IDS), eight_TRAIN_coverage_trial=True,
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
        need(all(int(p.count_nonzero()) == 0 for p in named.values()), 'All264 actually cleared before067 strict reload')
        load_checkpoint(runtime, named, final_ref, plan_ref, report)
        need(hashes(named) == final_hashes, 'Actual067 final save/clear/reload byte-exact')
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
                need(initial_scope is not None and base032.scope(runtime, named) == initial_scope, 'Original067 scope closure')
                with runtime.guard.work('capacity067_frozen_after', gpu_compute=False):
                    after = helpers.fingerprint(runtime, named)
                need(before == after == plan['frozen_base_fingerprint'] and all(p.grad is None for p in runtime.model.parameters()),
                    'Frozen originalSD2/VAE/text and all gradients cleared')
                need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                    and torch.equal(rng_cuda, torch.cuda.get_rng_state(0)), 'Only private scheduled067 noise consumed')
                need(runtime_flags(torch) == flags_before and {k: os.environ.get(k) for k in protected} == protected,
                    'Original runtime precision/determinism/thread flags and three protected variables unchanged')
                need(all(tensor_sha(conditions[cid]) == condition_hashes[cid]
                    and tensor_sha(targets[cid]) == target_hashes[cid]
                    and tensor_sha(weights[cid]) == weight_hashes[cid] for cid in IDS),
                    'All eight own detached E/teacher/weight caches unchanged')
                checked_files(plan)
                terminal_hashes = hashes(named)
                if report.get('final_trainable_hashes') is not None:
                    need(terminal_hashes == report['final_trainable_hashes'], 'Saved067 final264 exact after reload/closure')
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
                torch.save(dict(schema='train8_motion_coverage067_failure_only_v1', plan=plan_ref,
                    updates=report['updates'], microsteps=report['microsteps'], resumable=False, interface=INTERFACE,
                    motion_sidecars=motion_bindings(plan), candidate_ids=list(IDS), eight_TRAIN_coverage_trial=True,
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
    parser.add_argument('--root-reviewed-eight-teacher-coverage', action='store_true')
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    need(not (args.execute and args.freeze_plan), '067 metadata freeze and model execute are separate root actions')
    if args.execute:
        need(all((args.plan, args.plan_sha, args.out, args.root_authorized_source_sha)), 'Explicit067 frozen plan/source/output')
        report, ref = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha,
            root_reviewed_eight_teacher_coverage=args.root_reviewed_eight_teacher_coverage)
        print(json.dumps(dict(completed=report['completed'], terminal=ref, actual_UNet=report['actual_UNet'],
            microsteps=report['microsteps'], backwards=report['backwards'], updates=report['updates'])))
        return 0 if report['completed'] else 1
    need(args.plan is None and args.plan_sha is None and args.out is None, 'Default/freeze do not accept model run arguments')
    result = dict(prepared_only=True, source=geometry.binding(__file__), interface=INTERFACE,
        recipe=RECIPE, budget=BUDGET, comparison032_plan=BASE032, candidate_ids=list(IDS),
        future_run_inputs_read=False, torch_imported='torch' in sys.modules, models_loaded=False,
        plan_frozen=False, automatic_training=False, automatic_followup=False)
    if args.freeze_plan:
        need(args.root_reviewed_eight_teacher_coverage is True
            and args.root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact067 source before freeze')
        plan = expected_plan()
        path = geometry.path_for(args.freeze_plan)
        need(path.parent.parent == NS.resolve() and path.name == 'plan.json'
            and path.parent.name.startswith(PREFIX) and not path.parent.exists(), 'Exclusive new067 plan.json directory')
        path.parent.mkdir()
        geometry.save_new(path, plan)
        result.update(plan=geometry.binding(path), plan_frozen=True, future_run_inputs_read=True)
    need('torch' not in sys.modules, 'Default/CPU metadata067 must never import Torch or a model')
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
