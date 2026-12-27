"""Prepared-only single FiLM-regularized loss comparison against completed067.

Exact067 weighted epsilon + .1 raw-G0 + fixed .01 coefficient L2; no LPIPS/decoder/E.
Eight existing B01 teachers,128 exposures each,1024 updates,2048 UNet calls.
All1024 original067 t/noise draws, eight teachers/conditions/regions and264 initialization are unchanged.
Original TRAIN66 normalization and264 FiLM/LoRA tensors, only final1024.
Only the fixed coefficient regularizer changes; coordinate L2 is not scale invariant or a naturalness guarantee.
Default reads source only; root CPU freeze and GPU execution stay separate.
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
from . import train66_delta_film032 as base032
from . import train66_region_sft025 as teacher025
from . import train66_standard_sft020 as standard020
from . import train003005_film_capacity058 as base058
from . import train8_motion_coverage067 as base067

ROOT, NS, need = geometry.ROOT, geometry.NS, geometry.need
SCHEMA = 'train8_film_regularized071_plan_v1'
TERMINAL = 'train8_film_regularized071_actual_terminal_v1'
CHECKPOINT = 'train8_film_regularized071_checkpoint_v1'
IDS = ('LP32_003', 'LP32_005', 'LP32_001', 'LP32_019', 'LP32_025', 'LP32_027', 'LPX128_023', 'LPX128_027')
BID = 'B01'
FIRST_ID = 'LP32_005'
ROUND_ORDER = (FIRST_ID, 'LP32_003', *IDS[2:])
PREFIX = 'LP8_film_regularized071_'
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
COMPARISON067_SOURCE = dict(path='course/clfa_direction_sft_v1/train8_motion_coverage067.py',
    sha256='d587dcf5183ab9bfd7c563730d562692d13f9d638b99e4a242075ac3eafe1018')
COMPARISON067_PLAN = dict(path='outputs/course/clfa_direction_sft_v1/LP8_motion_coverage067_plan002/plan.json',
    sha256='347b551f6ac44ffda25008eb5cb897fcca69f9940226f881078d54529ae16094')
COMPARISON067_TERMINAL = dict(path='outputs/course/clfa_direction_sft_v1/LP8_motion_coverage067_train001/terminal_report.json',
    sha256='778b59a8726d710119613d58cc6160dbe4d0896722207822d756ab3034ec71ef')
FILM_REGULARIZER = dict(coefficient=.01,
    definition='one quarter sum over four sites of mean(gamma(current_condition)^2)+mean(beta(current_condition)^2)',
    condition='Same current own detached TRAIN66-standardized FP32[1,63] condition as epsilon forward',
    gamma_convention='Delta gamma: native output is (1+gamma)*h+beta; zero coefficients preserve native',
    equal_site_weight=True, channel_mean_per_part=True, gamma_beta_parts_not_concatenated_mean=True,
    coordinate_L2_not_scale_invariant=True, naturalness_guarantee=False, causal_root_cause_proved=False,
    additional_linear_head_forwards_per_micro=4, additional_G_E_VAE_forwards=0,
    existing_prediction_trace_comparison_rtol=1e-5, existing_prediction_trace_comparison_atol=1e-8,
    single_combined_backward=True, coefficient_sweep=False)
INTERFACE = base032.INTERFACE
RECIPE = dict(candidate_ids=list(IDS), b_id=BID, split='train', exposures_each=128, microsteps=1024, AdamW_updates=1024,
    accumulation=1, timestep='003/005 exact first128058 draws; six067 private discrete uniform0..999 streams',
    noise='003/005 exact first128058 seeds; six067 fixed namespace seeds; private CPU Torch Generator, no global draw',
    ordering=list(ROUND_ORDER), balanced_rounds=128,
    loss='own_teacher_region_weighted_epsilon_MSE + .1*same_weight_raw_G0_prediction_MSE + .01*FiLM_output_coefficient_L2',
    film_regularizer=FILM_REGULARIZER,
    anchor_coefficient=.1, motion_film_learning_rate=1e-3, native_LoRA_learning_rate=1e-4,
    betas=[.9, .999], eps=1e-8, weight_decay=0., gradient_clip_norm=1., precision='FP32',
    fresh_G0=True, failed_parent_loaded=False, auxiliary_loss=True, decoded_loss=False,
    eight_TRAIN_FiLM_regularized_trial=True, controlled_loss_only_ablation=True,
    condition_causality_claimed=False, generalization_claimed=False,
    TRAIN66_normalization_reused=True, eight_case_normalization_refit=False,
    selected_checkpoint='Only final1024; no intermediate selection', automatic_extension=False)
BUDGET = dict(microsteps=1024, AdamW_updates=1024, accumulation=1, raw_G0_UNet=1024,
    trainable_G_UNet=1024, total_UNet=2048, backwards=1024, qX_sample_calls=1024,
    new_noise_draws=1024, E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0,
    images=0, sampling_steps=0, independent_preflight_calls=0, final_checkpoints=1,
    TRAIN_sources=8, exposures_each=128, VAL=0, test64=0,
    FiLM_regularizer_calls=1024, FiLM_regularizer_head_forwards=4096)


def schedule_for():
    """Use the exact completed0671024-row schedule, including its private seeds."""
    return base067.schedule_for()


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
    need(geometry.binding(base067.__file__) == geometry.checked(COMPARISON067_SOURCE), 'Exact completed067 comparison source')
    comparison = base067.validate_plan(COMPARISON067_PLAN)
    prior_terminal = geometry.read(COMPARISON067_TERMINAL)
    base067.validate_training(COMPARISON067_TERMINAL, prior_terminal['final_checkpoint'], COMPARISON067_PLAN)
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
    code[COMPARISON067_SOURCE['path']] = geometry.checked(COMPARISON067_SOURCE)
    code['course/clfa_direction_sft_v1/train8_film_regularized071.py'] = geometry.binding(__file__)
    for reference in code.values(): geometry.checked(reference)
    plan.update(schema=SCHEMA, frozen=True, source=geometry.binding(__file__), code=code,
        comparison032_plan=BASE032, schedule058_plan=SCHEDULE058_PLAN, schedule058_source=SCHEDULE058_SOURCE,
        candidate_adoption=adoption, actual_bounded_TRAIN_records=8,
        comparison067_source=COMPARISON067_SOURCE, comparison067_plan=COMPARISON067_PLAN,
        comparison067_terminal=COMPARISON067_TERMINAL, film_regularizer=FILM_REGULARIZER,
        expected_initial_trainable_hashes=prior_terminal['initial_trainable_hashes'],
        expected_condition_hashes=prior_terminal['actual_condition_hashes'],
        expected_target_latent_hashes=prior_terminal['target_latent_hashes'],
        previous_metadata_is_not_parent_weights=True, records=records, motion_records=motions,
        region_records=regions, B_records={BID: base['B_records'][BID]},
        effective_region_exclusions={cid: base['effective_region_exclusions'].get(cid, {}) for cid in IDS},
        effective_mask_receipts={cid: base['effective_mask_receipts'][cid] for cid in IDS},
        interface=INTERFACE, recipe=RECIPE, budget=BUDGET, schedule=schedule_for(),
        candidate_ids=list(IDS), scope='One loss-only comparison against completed067: exact eight TRAIN1024 schedule plus fixed FiLM coefficient regularizer',
        normalization_scope='Reuse frozen031 TRAIN66 statistics unchanged; no eight-case refit',
        teacher_cache_container='Existing66 container deserialized; only selected8 own targets retained for training',
        teacher_latent_role='Only own q(Xprime,t,noise) target; never an inference condition',
        E63_to_G=False, legacy_DECA_E63_to_G=False, numerical_LP_delta_to_G=True,
        old_heatmaps_to_G=False, A_RGB_to_G=False, fresh_G0=True, failed_parent_loaded=False,
        auxiliary_loss=True, decoded_attribute_loss=False, test_or_val_used=False,
        selected_checkpoint='Only final1024', automatic_training=False, automatic_followup=False,
        quality_improvement_claimed=False, semantic_success_claimed=False,
        controlled_loss_only_ablation=True, condition_causality_claimed=False, generalization_claimed=False)
    unchanged = ('records', 'motion_records', 'region_records', 'B_records', 'schedule', 'interface',
        'motion_normalization', 'loss_weighting', 'effective_region_exclusions', 'effective_mask_receipts',
        'teacher_cache', 'expected_LoRA_initial_hashes', 'frozen_base_fingerprint', 'assets_plan')
    need(all(plan[k] == comparison[k] for k in unchanged), '071 exact067 data/conditioning/masks/schedule/264 scope/base')
    expected_recipe = dict(comparison['recipe'])
    del expected_recipe['eight_TRAIN_coverage_trial']
    expected_recipe.update(loss=RECIPE['loss'], auxiliary_loss=True, eight_TRAIN_FiLM_regularized_trial=True,
        controlled_loss_only_ablation=True, film_regularizer=FILM_REGULARIZER)
    expected_budget = dict(comparison['budget'], FiLM_regularizer_calls=1024, FiLM_regularizer_head_forwards=4096)
    need(RECIPE == expected_recipe and BUDGET == expected_budget
        and all(plan['code'][k] == v for k, v in comparison['code'].items()),
        'Only fixed+.01 FiLM output-coordinate L2 differs from actual067 recipe; same prior code bytes')
    return plan


def validate_plan(reference):
    plan = geometry.read(reference)
    need(plan == expected_plan(), 'Frozen071 eight-case data/normalization/code/schedule/recipe changed')
    return plan


def hashes(named): return base032.hashes(named)
def motion_bindings(plan): return base032.motion_bindings(plan)


def checkpoint_metadata(final_ref, plan_ref, plan, trainable_hashes):
    return dict(checkpoint=final_ref, plan=plan_ref, updates=1024, microsteps=1024, backwards=1024,
        trainable_hashes=trainable_hashes, interface=INTERFACE, motion_sidecars=motion_bindings(plan),
        candidate_ids=list(IDS), eight_TRAIN_FiLM_regularized_trial=True, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False,
        controlled_loss_only_ablation=True, film_regularizer=FILM_REGULARIZER)


def validate_counts(report):
    need(report['microsteps'] == report['backwards'] == report['backward_attempts']
        == report['new_noise_draws'] == report['qX_sample_calls'] == report['updates'] == 1024
        and report['FiLM_regularizer_calls'] == 1024 and report['FiLM_regularizer_head_forwards'] == 4096
        and report['FiLM_regularizer_trace_site_comparisons'] == 4096
        and report['actual_UNet'] == 2048 and report['raw_G0_UNet'] == report['trainable_G_UNet'] == 1024
        and report['per_source_exposures'] == {cid: 128 for cid in IDS} and report['per_B_exposures'] == {BID: 1024}
        and report['VAE_encodes'] == report['VAE_decodes'] == report['E_extractions']
        == report['M_forwards'] == report['images'] == report['sampling_steps'] == 0,
        'Exact0711024 updates/2048 UNet/4096 linear heads; no extra G/E/VAE forwards')


def validate_training(terminal_ref, final_ref, plan_ref):
    report, plan = geometry.read(terminal_ref), validate_plan(plan_ref)
    geometry.checked(final_ref)
    validate_counts(report)
    need(report['schema'] == TERMINAL and report['completed'] is True and report['source'] == plan['source']
        and report['plan'] == plan_ref and report['final_checkpoint'] == final_ref
        and report['interface'] == INTERFACE and report['motion_sidecars'] == motion_bindings(plan)
        and report['candidate_ids'] == list(IDS) and report['eight_TRAIN_FiLM_regularized_trial'] is True
        and report['candidate_adoption'] == plan['candidate_adoption'] and report['controlled_loss_only_ablation'] is True
        and report['film_regularizer'] == plan['film_regularizer'] == FILM_REGULARIZER
        and report['first_FiLM_regularizer_zero'] is True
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
        'Only genuine completed071 eight-TRAIN final1024 with264 tensors and actual closure')
    need(geometry.path_for(final_ref['path']).name == 'final.pt'
        and geometry.path_for(final_ref['path']).parent == geometry.path_for(terminal_ref['path']).parent,
        'Actual071 final/terminal directory')
    need(geometry.checked(report['final_checkpoint_sidecar']) == geometry.binding(str(geometry.path_for(final_ref['path']))+'.json')
        and geometry.read(report['final_checkpoint_sidecar']) == checkpoint_metadata(final_ref, plan_ref, plan,
            report['final_trainable_hashes']), 'Exact071 final sidecar')
    return report


def load_checkpoint(runtime, named, final_ref, plan_ref, trained):
    plan = validate_plan(plan_ref)
    base032.assert_scope(runtime, named)
    need(trained['schema'] == TERMINAL and trained['completed'] is True
        and trained['final_checkpoint'] == final_ref and trained['plan'] == plan_ref
        and trained['candidate_ids'] == list(IDS) and trained['motion_sidecars'] == motion_bindings(plan),
        'Actual071 completed eight-action final binding')
    geometry.checked(final_ref)
    geometry.checked(trained['final_checkpoint_sidecar'])
    value = runtime.torch.load(geometry.path_for(final_ref['path']), map_location='cpu', weights_only=True)
    need(set(value) == {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state',
        'clean_G0', 'failed_parent', 'interface', 'motion_sidecars', 'candidate_ids', 'eight_TRAIN_FiLM_regularized_trial',
        'film_regularizer', 'controlled_loss_only_ablation',
        'quality_improvement_claimed', 'semantic_success_claimed', 'condition_causality_claimed',
        'generalization_claimed', 'automatic_resume_allowed'}
        and value['schema'] == CHECKPOINT and value['plan'] == plan_ref
        and value['updates'] == value['microsteps'] == value['backwards'] == 1024
        and value['clean_G0'] is True and value['failed_parent'] is False and value['interface'] == INTERFACE
        and value['motion_sidecars'] == motion_bindings(plan) and value['candidate_ids'] == list(IDS)
        and value['eight_TRAIN_FiLM_regularized_trial'] is True
        and value['film_regularizer'] == FILM_REGULARIZER and value['controlled_loss_only_ablation'] is True
        and all(value[k] is False for k in ('quality_improvement_claimed', 'semantic_success_claimed',
            'condition_causality_claimed', 'generalization_claimed', 'automatic_resume_allowed'))
        and set(value['trainable_state']) == set(named), 'Strict new071 final schema/264 tensor whitelist; no parent loading')
    saved_hashes = hashes(value['trainable_state'])
    need(saved_hashes == trained['final_trainable_hashes'] and geometry.read(trained['final_checkpoint_sidecar'])
        == checkpoint_metadata(final_ref, plan_ref, plan, saved_hashes), 'Exact071264 tensor hashes and sidecar')
    with runtime.torch.no_grad():
        for name, parameter in named.items():
            tensor = value['trainable_state'][name]
            need(tensor.shape == parameter.shape and tensor.dtype == parameter.dtype and tensor.device.type == 'cpu'
                and bool(tensor.isfinite().all()), 'Finite exact071 CPU tensor')
            parameter.copy_(tensor.to(parameter.device))
            parameter.grad = None
    need(hashes(named) == saved_hashes, 'All264071 final tensors strict reload byte-exactly')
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
    for reference in (COMPARISON067_SOURCE, COMPARISON067_PLAN, COMPARISON067_TERMINAL): geometry.checked(reference)
    for row, region, motion in zip(plan['records'], plan['region_records'], plan['motion_records']):
        need(row['candidate_id'] == region['candidate_id'] == motion['candidate_id'], 'Own teacher/region/motion file binding')
        for ref in (row['teacher'], row['native_B_receipt'], region['teacher_receipt'], motion['source_receipt']):
            geometry.checked(ref)


def runtime_flags(torch):
    return dict(grad_enabled=torch.is_grad_enabled(), deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        num_threads=torch.get_num_threads())


def film_regularizer(runtime, condition, audit, report):
    """Connected coefficient output L2, four Linear calls, no native model call."""
    from .motion_delta_film031.adapter import SITES
    torch = runtime.torch; adapter = runtime.film_route.adapter
    need(torch.is_grad_enabled() and adapter.validate_condition(condition) == 1, 'Current detached own condition for regularizer')
    forward_traces = audit['film_site_traces'][:audit['forward_film_site_trace_count']]
    need(len(forward_traces) == 4, 'Only the already-existing pre-backward prediction traces')
    gamma_parts, beta_parts, sites = [], [], []
    report['FiLM_regularizer_calls'] += 1
    with torch.autocast(device_type=condition.device.type, enabled=False):
        for (scale, _, channels), trace in zip(SITES, forward_traces):
            coefficients = adapter.heads[str(scale)](condition)
            report['FiLM_regularizer_head_forwards'] += 1
            need(coefficients.shape == (1, 2*channels) and coefficients.dtype == torch.float32 and coefficients.requires_grad,
                'Actual FP32 current-condition head output')
            gamma, beta = coefficients.chunk(2, dim=1)
            gamma_square_mean, beta_square_mean = gamma.square().mean(), beta.square().mean()
            actual_gamma, actual_beta = float(gamma_square_mean.detach()), float(beta_square_mean.detach())
            trace_gamma, trace_beta = trace['actual_gamma_RMS']**2, trace['actual_beta_RMS']**2
            need(trace['scale'] == scale and trace['actual_captured_condition_sha256'] == audit['actual_condition_sha256']
                and gamma_square_mean.requires_grad and beta_square_mean.requires_grad
                and all(math.isclose(actual, expected,
                    rel_tol=FILM_REGULARIZER['existing_prediction_trace_comparison_rtol'],
                    abs_tol=FILM_REGULARIZER['existing_prediction_trace_comparison_atol'])
                    for actual, expected in ((actual_gamma, trace_gamma), (actual_beta, trace_beta))),
                'Regularizer must use the same own condition and pre-step parameters as actual epsilon prediction')
            report['FiLM_regularizer_trace_site_comparisons'] += 1
            sites.append(dict(scale=scale, gamma_square_mean=actual_gamma, beta_square_mean=actual_beta,
                prediction_gamma_RMS_squared=trace_gamma, prediction_beta_RMS_squared=trace_beta,
                requires_grad=True, same_pre_step_prediction_trace_close=True))
            gamma_parts.append(gamma_square_mean); beta_parts.append(beta_square_mean)
        need(len(gamma_parts) == len(beta_parts) == 4, 'Exactly four equal-weight FiLM sites')
        gamma_MSE = torch.stack(gamma_parts).mean()
        beta_MSE = torch.stack(beta_parts).mean()
        regularizer = gamma_MSE+beta_MSE
    need(regularizer.requires_grad and bool(regularizer.isfinite()) and float(regularizer.detach()) >= 0.,
        'Finite connected FiLM coefficient L2; never use detached JSON traces or parameter L2')
    return regularizer, gamma_MSE, beta_MSE, sites


def execute(plan_ref, output, *, root_authorized_source_sha, root_reviewed_film_regularization):
    need(root_reviewed_film_regularization is True
        and root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact071 fixed FiLM regularization source')
    protected = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG', 'PYTORCH_CUDA_ALLOC_CONF')}
    need(protected == dict(CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'), 'Original rootGPU0 Guard and three environment variables')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    need(out.parent == NS.resolve() and out.name.startswith(PREFIX) and not out.exists(), 'Exclusive new071 run; no restart/overwrite')
    out.mkdir()
    report = dict(schema=TERMINAL, source=plan['source'], plan=plan_ref, completed=False,
        interface=INTERFACE, comparison032_plan=BASE032, schedule058_plan=SCHEDULE058_PLAN,
        schedule058_source=SCHEDULE058_SOURCE, candidate_adoption=plan['candidate_adoption'],
        controlled_loss_only_ablation=True, film_regularizer=FILM_REGULARIZER,
        comparison067_source=COMPARISON067_SOURCE, comparison067_plan=COMPARISON067_PLAN,
        comparison067_terminal=COMPARISON067_TERMINAL,
        motion_sidecars=motion_bindings(plan), loss_weighting=plan['loss_weighting'], candidate_ids=list(IDS),
        eight_TRAIN_FiLM_regularized_trial=True, pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        updates=0, microsteps=0, backwards=0, backward_attempts=0, actual_UNet=0,
        raw_G0_UNet=0, trainable_G_UNet=0, qX_sample_calls=0, new_noise_draws=0,
        E_extractions=0, M_forwards=0, VAE_encodes=0, VAE_decodes=0, images=0, sampling_steps=0,
        fresh_G0=True, failed_parent_loaded=False, optimizer_created=False, test_or_val_used=False,
        auxiliary_loss=True, automatic_followup=False, quality_improvement_claimed=False,
        semantic_success_claimed=False, condition_causality_claimed=False, generalization_claimed=False,
        clipped_updates=0, maximum_preclip_norm=0., fresh_zero_checks=[],
        per_source_exposures={cid: 0 for cid in IDS}, per_B_exposures={BID: 0},
        forward_film_site_entries=0, checkpoint_replay_film_site_entries=0,
        FiLM_regularizer_calls=0, FiLM_regularizer_head_forwards=0, first_FiLM_regularizer_zero=False,
        FiLM_regularizer_trace_site_comparisons=0,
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
            and initial_hashes == plan['expected_initial_trainable_hashes']
            and all(int(p.detach().count_nonzero()) == 0 for n, p in named.items() if n.startswith('film.')),
            'Same256 native-LoRA initialization and eight zero FiLM tensors; no trained parent')
        with runtime.guard.work('capacity071_frozen_before', gpu_compute=False):
            before = helpers.fingerprint(runtime, named)
        need(before == plan['frozen_base_fingerprint'], 'Same clean original SD2 base fingerprint')
        report.update(initial_trainable_hashes=initial_hashes, original_LoRA_initialization_exact=True,
            initial_FiLM_all_zero=True, frozen_before=before, total_trainable_tensors=264, total_trainable_parameters=1280512)

        def forbid_vae(kind):
            def forbidden(module, args):
                report[kind] += 1
                raise ValueError('071 uses existing caches only; VAE forwards forbidden')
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
        need(len(set(condition_hashes.values())) == 8 and condition_hashes == plan['expected_condition_hashes']
            and target_hashes == plan['expected_target_latent_hashes'], 'Exact actual067 eight conditions and target latents')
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
            with runtime.guard.work('capacity071_micro_'+str(micro)):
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
                        'First071005 fresh-zero actual prediction equals G0; micro2 is already updated')
                    report['fresh_zero_checks'].append(dict(microstep=1, candidate_id=cid, b_id=BID, exact=True))
                epsilon = teacher025.weighted_mse(predicted-noise, weights[cid])
                anchor = teacher025.weighted_mse(predicted-raw, weights[cid])
                main_loss = epsilon+.1*anchor
                film_R, film_gamma_MSE, film_beta_MSE, film_sites = film_regularizer(runtime, condition, audit, report)
                film_contribution = FILM_REGULARIZER['coefficient']*film_R
                loss = main_loss+film_contribution
                if micro == 1:
                    need(float(film_R.detach()) == float(film_gamma_MSE.detach()) == float(film_beta_MSE.detach()) == 0.,
                        'Zero-initialized FiLM has zero regularizer; no extra gradient probe')
                    report['first_FiLM_regularizer_zero'] = True
                need(loss.requires_grad and bool(loss.isfinite()), 'Finite connected071 epsilon+.1rawG0+.01FiLM coefficient L2')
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
                        raw=raw.cpu(), predicted=predicted.detach().cpu(), gradients=gradients,
                        film_regularizer=FILM_REGULARIZER, FiLM_regularizer_R=film_R.detach().cpu(),
                        FiLM_gamma_MSE=film_gamma_MSE.detach().cpu(), FiLM_beta_MSE=film_beta_MSE.detach().cpu()), out/'first_micro_evidence.pt')
                    report['first_micro_evidence'] = geometry.binding(out/'first_micro_evidence.pt')
                report['per_source_exposures'][cid] += 1
                report['per_B_exposures'][BID] += 1
                report['forward_film_site_entries'] += audit['forward_film_site_trace_count']
                report['checkpoint_replay_film_site_entries'] += max(0, len(audit['film_site_traces'])-audit['forward_film_site_trace_count'])
                entry = dict(item, b_id=BID, epsilon_MSE=float(epsilon.detach()), anchor_MSE=float(anchor.detach()),
                    loss=float(loss.detach()), main_loss=float(main_loss.detach()),
                    FiLM_regularizer_R=float(film_R.detach()), FiLM_gamma_MSE=float(film_gamma_MSE.detach()),
                    FiLM_beta_MSE=float(film_beta_MSE.detach()), FiLM_regularizer_contribution=float(film_contribution.detach()),
                    FiLM_regularizer_sites=film_sites, FiLM_regularizer_requires_grad=film_R.requires_grad,
                    unweighted_epsilon_MSE=float((predicted.detach()-noise).square().mean()),
                    unweighted_anchor_MSE=float((predicted.detach()-raw).square().mean()),
                    state_sha256=tensor_sha(state), noise_sha256=tensor_sha(noise), condition_sha256=condition_hash,
                    FiLM_gradients={k: v for k, v in gradients.items() if k != 'per_tensor'}, region_weight=receipts[cid])
                norm = float(torch.nn.utils.clip_grad_norm_(list(named.values()), 1.))
                need(math.isfinite(norm), 'Finite071 preclip gradient norm')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                report['updates'] += 1
                report['clipped_updates'] += int(norm > 1.)
                report['maximum_preclip_norm'] = max(report['maximum_preclip_norm'], norm)
                entry.update(updates=report['updates'], preclip_norm=norm)
                need(base032.scope(runtime, named) == initial_scope, 'Original071264 scope/flags/callables restored after micro')
                del predicted, raw, loss, main_loss, epsilon, anchor, film_R, film_gamma_MSE, film_beta_MSE, film_contribution, state, noise
            with (out/'training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
            print(json.dumps(dict(microstep=micro, updates=report['updates'], loss=entry['loss'])), flush=True)
        report['actual_UNet'] = runtime.unet_calls
        validate_counts(report)
        final_hashes, final = hashes(named), out/'final.pt'
        torch.save(dict(schema=CHECKPOINT, plan=plan_ref, updates=1024, microsteps=1024, backwards=1024,
            trainable_state={n: p.detach().cpu().clone() for n, p in named.items()}, clean_G0=True, failed_parent=False,
            interface=INTERFACE, motion_sidecars=motion_bindings(plan), candidate_ids=list(IDS), eight_TRAIN_FiLM_regularized_trial=True,
            film_regularizer=FILM_REGULARIZER, controlled_loss_only_ablation=True,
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
        need(all(int(p.count_nonzero()) == 0 for p in named.values()), 'All264 actually cleared before071 strict reload')
        load_checkpoint(runtime, named, final_ref, plan_ref, report)
        need(hashes(named) == final_hashes, 'Actual071 final save/clear/reload byte-exact')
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
                need(initial_scope is not None and base032.scope(runtime, named) == initial_scope, 'Original071 scope closure')
                with runtime.guard.work('capacity071_frozen_after', gpu_compute=False):
                    after = helpers.fingerprint(runtime, named)
                need(before == after == plan['frozen_base_fingerprint'] and all(p.grad is None for p in runtime.model.parameters()),
                    'Frozen originalSD2/VAE/text and all gradients cleared')
                need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                    and torch.equal(rng_cuda, torch.cuda.get_rng_state(0)), 'Only private scheduled071 noise consumed')
                need(runtime_flags(torch) == flags_before and {k: os.environ.get(k) for k in protected} == protected,
                    'Original runtime precision/determinism/thread flags and three protected variables unchanged')
                need(all(tensor_sha(conditions[cid]) == condition_hashes[cid]
                    and tensor_sha(targets[cid]) == target_hashes[cid]
                    and tensor_sha(weights[cid]) == weight_hashes[cid] for cid in IDS),
                    'All eight own detached E/teacher/weight caches unchanged')
                checked_files(plan)
                terminal_hashes = hashes(named)
                if report.get('final_trainable_hashes') is not None:
                    need(terminal_hashes == report['final_trainable_hashes'], 'Saved071 final264 exact after reload/closure')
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
                torch.save(dict(schema='train8_film_regularized071_failure_only_v1', plan=plan_ref,
                    updates=report['updates'], microsteps=report['microsteps'], resumable=False, interface=INTERFACE,
                    motion_sidecars=motion_bindings(plan), candidate_ids=list(IDS), eight_TRAIN_FiLM_regularized_trial=True,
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
    parser.add_argument('--root-reviewed-film-regularization', action='store_true')
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    need(not (args.execute and args.freeze_plan), '071 metadata freeze and model execute are separate root actions')
    if args.execute:
        need(all((args.plan, args.plan_sha, args.out, args.root_authorized_source_sha)), 'Explicit071 frozen plan/source/output')
        report, ref = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha,
            root_reviewed_film_regularization=args.root_reviewed_film_regularization)
        print(json.dumps(dict(completed=report['completed'], terminal=ref, actual_UNet=report['actual_UNet'],
            microsteps=report['microsteps'], backwards=report['backwards'], updates=report['updates'])))
        return 0 if report['completed'] else 1
    need(args.plan is None and args.plan_sha is None and args.out is None, 'Default/freeze do not accept model run arguments')
    result = dict(prepared_only=True, source=geometry.binding(__file__), interface=INTERFACE,
        recipe=RECIPE, budget=BUDGET, comparison032_plan=BASE032, candidate_ids=list(IDS),
        future_run_inputs_read=False, torch_imported='torch' in sys.modules, models_loaded=False,
        plan_frozen=False, automatic_training=False, automatic_followup=False)
    if args.freeze_plan:
        need(args.root_reviewed_film_regularization is True
            and args.root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root reviewed exact071 source before freeze')
        plan = expected_plan()
        path = geometry.path_for(args.freeze_plan)
        need(path.parent.parent == NS.resolve() and path.name == 'plan.json'
            and path.parent.name.startswith(PREFIX) and not path.parent.exists(), 'Exclusive new071 plan.json directory')
        path.parent.mkdir()
        geometry.save_new(path, plan)
        result.update(plan=geometry.binding(path), plan_frozen=True, future_run_inputs_read=True)
    need('torch' not in sys.modules, 'Default/CPU metadata071 must never import Torch or a model')
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
