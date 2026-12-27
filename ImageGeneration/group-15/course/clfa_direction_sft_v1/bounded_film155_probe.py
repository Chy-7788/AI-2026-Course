"""NEW155 fixed six-source, same031Runtime uncapped/bounded071 diagnostic.

Default: source metadata only. Explicit CPUfreeze reads necessary metadata and
six cached numerical conditions, never Torch/teacher latent payloads. Root
separately reviews, freezes, checks resources and manually launches one GPU0
execute. Twelve images, zero training/score/newE/retry/automatic followup.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry
from .bounded_film155_operator import ARMS, C, FORMULA

ROOT, NS, need = geometry.ROOT, geometry.NS, geometry.need
SCHEMA = 'bounded_film155_plan_v1'
TERMINAL = 'bounded_film155_actual_terminal_v1'
MANIFEST = 'bounded_film155_image_manifest_v1'
PREFIX = 'LP6_bounded155_'
IDS = ('LP32_003', 'LP32_005', 'LPXVALNEW_007', 'LPXVAL32_014', 'LPXVAL32_025', 'LPXVALNEW_000')
ENV = dict(CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
BUDGET = dict(images=12, UNet=552, physical_UNet_rows=1104, VAE_decodes=12,
              updates=0, new_E=0, VAE_encodes=0)
SELECTION = dict(path='tmp/155_prepared/root155_selected_single_diagnostic001.json',
    sha256='71e1c062c3aa1b88ec71e5ecacdd0ef3f006e4aee80672fca68dd5f8635e4722')
PLAN071 = dict(path='outputs/course/clfa_direction_sft_v1/LP8_film_regularized071_plan001/plan.json',
    sha256='08a898e09ec24078ce564c04ac2a7b89b3ab11fe8840955214b71dec25bb79aa')
TERMINAL071 = dict(path='outputs/course/clfa_direction_sft_v1/LP8_film_regularized071_train001/terminal_report.json',
    sha256='cc381a13e9ff5d8773b60aae38f521d7f42e35b716e2d26a0730381d3244b848')
EXIT071 = dict(path='outputs/course/clfa_direction_sft_v1/LP8_film_regularized071_root_launch001/root_observed_exit.json',
    sha256='ec8360e92ab89a69ec3ab0ce12216688908a0c0ceb0b9bfcf5b1e250f9e2a0e5')
FINAL071 = dict(path='outputs/course/clfa_direction_sft_v1/LP8_film_regularized071_train001/final.pt',
    sha256='d6ce38ff8120eee5f50eb6554f4fd1cdea48a7cba26898dc91744c3f84e0b4ae')
PLAN133 = dict(path='outputs/course/clfa_direction_sft_v1/LP40_film31_eval133_plan001/plan.json',
    sha256='2df82420e3e0bb40ed3a8c72ad05f9ce381ca89124800c88dc96fa073907b978')
SOURCE071 = dict(path='course/clfa_direction_sft_v1/train8_film_regularized071.py',
    sha256='82056a1411db4f97510bcf80265c54436ab30c1a8589218c7e5ef0b85f7bde0a')
PAIR_FIELDS = ('seed', 'FaRL_on', 'B_concat_sha256', 'B_latent_sha256', 'mask_sha256',
    'empty_text_sha256', 'source_B_tensor_sha256', 'target_A_tensor_sha256',
    'initial_noise_sha256', 'initial_latent_sha256', 'step_noise_sha256', 'timesteps',
    'CFG', 'eta', 'hard_sampler_projection', 'final_B_pasteback')


def now():
    return datetime.now(timezone.utc).isoformat()


def source():
    return geometry.binding(__file__)


def operator_source():
    return geometry.binding(ROOT/'course/clfa_direction_sft_v1/bounded_film155_operator.py')


def pin_all(refs):
    result = {}
    for ref in refs:
        actual = geometry.checked(ref)
        need(actual['path'] not in result or result[actual['path']] == actual,
             'One exact155 SHA per necessary input')
        result[actual['path']] = actual
    return list(result.values())


def condition_sha(value):
    import numpy as np
    need(value.shape == (1, 63) and value.dtype == np.float32 and bool(np.isfinite(value).all()),
         'Own finite original FP32 cached condition')
    return hashlib.sha256(str(('torch.float32', (1, 63))).encode()+value.tobytes(order='C')).hexdigest()


def training_metadata():
    """Bind actual071 final without replaying deleted historical067 weights.

    Original071 validate_plan recursively opens historical experiments. Here
    metadata is already exact-SHA fixed; original complete schema/sidecar and
    all264 final tensor hashes are checked again by the explicit GPU loader.
    """
    from . import train8_film_regularized071 as original
    need(geometry.binding(original.__file__) == geometry.checked(SOURCE071), 'Exact original071 source')
    plan, trained = geometry.read(PLAN071), geometry.read(TERMINAL071)
    receipt = geometry.read(EXIT071)
    observed, finished = (datetime.fromisoformat(value)
                          for value in (receipt['observed_utc'], trained['finished_utc']))
    need(type(receipt.get('exit_code')) is int and receipt['exit_code'] == 0
         and type(receipt.get('child_pid')) is int and receipt['child_pid'] == trained['pid']
         and observed.tzinfo is not None and finished.tzinfo is not None and observed >= finished,
         'Genuine original071 EXIT0 binds actual completed training PID/time')
    original.validate_counts(trained)
    need(plan['schema'] == original.SCHEMA and plan['frozen'] is True
         and plan['source'] == trained['source'] == SOURCE071
         and trained['schema'] == original.TERMINAL and trained['completed'] is True
         and trained['plan'] == PLAN071 and trained['final_checkpoint'] == FINAL071
         and trained['candidate_ids'] == plan['candidate_ids'] == list(original.IDS)
         and trained['total_trainable_tensors'] == 264 and trained['total_trainable_parameters'] == 1280512
         and len(trained['final_trainable_hashes']) == 264
         and trained['final_trainable_hashes'] == trained['terminal_trainable_hashes']
         and trained['motion_sidecars'] == original.motion_bindings(plan)
         and trained['fresh_G0'] is True and trained['failed_parent_loaded'] is False
         and trained['test_or_val_used'] is False and trained['automatic_followup'] is False
         and all(trained[key] is True for key in ('frozen_exact', 'cleanup_frozen', 'all_gradients_None',
            'flags_callables_restored', 'files_unchanged', 'RNG_unchanged', 'runtime_closed', 'final_clear_reload_verified'))
         and not any(key in trained for key in ('error', 'cleanup_error', 'runtime_close_error', 'artifact_error')),
         'Only original completed071 final1024/264 with unchanged actual closure')
    geometry.checked(FINAL071)
    sidecar = trained['final_checkpoint_sidecar']
    need(geometry.path_for(sidecar['path']) == geometry.path_for(str(geometry.path_for(FINAL071['path']))+'.json')
         and geometry.read(sidecar) == original.checkpoint_metadata(FINAL071, PLAN071, plan,
             trained['final_trainable_hashes']), 'Exact071 final sidecar metadata')
    return original, plan, trained, sidecar


def build_plan():
    need('torch' not in sys.modules, '155 CPUfreeze must not import Torch or deserialize weights')
    selected = geometry.read(SELECTION)
    need(selected['schema'] == 'root155_single_diagnostic_selection_v1'
         and selected['reviewer'] == '/root' and selected['frozen'] is True
         and tuple(selected['ids']) == IDS and selected['c'] == C and selected['operation'] == FORMULA
         and selected['budget'] == BUDGET and selected['threshold_sweep'] is False
         and selected['models_started'] == 0 and selected['automatic_followup'] is False,
         'Exact Root155 fixed six-source/c=.75/zero-update selection')
    original, training, trained, sidecar = training_metadata()
    old = geometry.read(PLAN133)
    need(old['schema'] == 'train8_film31_eval133_plan_v1'
         and training['motion_normalization'] == old['motion_normalization']
         and training['B_records']['B01'] == old['shared_native_B']
         and all(training[key] == old[key] for key in ('assets_plan', 'interface',
            'expected_initial_trainable_hashes', 'expected_LoRA_initial_hashes', 'frozen_base_fingerprint')),
         'OriginalG0/B01/TRAIN66 normalization/264 initialization remain fixed')
    # Normalize legacy code paths from their explicit relative keys, preserving
    # every original source SHA. This does not normalize audit semantics.
    code = {key: dict(path=key, sha256=ref['sha256']) for key, ref in training['code'].items()}
    code[source()['path']], code[operator_source()['path']] = source(), operator_source()
    refs = [SELECTION, PLAN071, TERMINAL071, EXIT071, FINAL071, sidecar, PLAN133, *code.values(),
        old['assets_plan'], old['motion_normalization'], old['shared_native_B']['native_B_receipt'],
        old['shared_native_B']['native_B_condition']]
    from .motion_delta_film031 import prepare as motion
    rows, hashes = [], {}
    for cid in IDS:
        matches = [row for row in old['records'] if row['candidate_id'] == cid]
        need(len(matches) == 1, 'One own155 source, no replacement')
        raw = matches[0]
        row = {key: copy.deepcopy(raw[key]) for key in ('candidate_id', 'sample_id', 'group_id',
            'split', 'b_id', 'cohort', 'A_display_only', 'B', 'motion_record', 'expected_pair_trace')}
        need(row['b_id'] == 'B01' and row['motion_record']['candidate_id'] == cid
             and set(row['expected_pair_trace']) == set(PAIR_FIELDS), 'Own cachedE/B01 controls')
        if cid in original.IDS:
            need(row['motion_record'] == next(r for r in training['motion_records'] if r['candidate_id'] == cid),
                 'Same original071 gradient-TRAIN motion condition')
        value = motion.load_condition(row['motion_record'], old['motion_normalization'])
        hashes[cid] = condition_sha(value)
        need(hashes[cid] == old['expected_condition_tensor_hashes'][cid], 'Original own E condition bytes')
        rows.append(row)
        refs.extend((row['A_display_only'], row['B'], row['motion_record']['condition'],
                     row['motion_record']['source_condition'], row['motion_record']['source_receipt']))
    need('torch' not in sys.modules, 'CPUfreeze reads metadata/numpy only, no teacher payload or model')
    return dict(schema=SCHEMA, frozen=True, source=source(), operator=operator_source(),
        selection=SELECTION, training_plan=PLAN071, training_terminal=TERMINAL071,
        root_training_exit=EXIT071, checkpoint=FINAL071, checkpoint_sidecar=sidecar, original133_plan=PLAN133,
        expected_loaded_trainable_hashes=trained['final_trainable_hashes'],
        expected_initial_trainable_hashes=training['expected_initial_trainable_hashes'],
        expected_LoRA_initial_hashes=training['expected_LoRA_initial_hashes'],
        frozen_base_fingerprint=training['frozen_base_fingerprint'], assets_plan=old['assets_plan'],
        shared_native_B=old['shared_native_B'], interface=old['interface'],
        motion_normalization=old['motion_normalization'], expected_condition_tensor_hashes=hashes,
        candidate_ids=list(IDS), arms=list(ARMS), records=rows, budget=BUDGET, c=C, formula=FORMULA,
        code=code, input_refs=pin_all(refs), environment=ENV, seed=0, native_steps=46,
        runtime='Original motion_delta_film031.Runtime and original ResourceGuard',
        original119_Runtime_used=False, teacher_payloads_read=False, new_E=False,
        same_runtime_two_arms=True, historical_PNG_only_secondary=True,
        historical_PNG_pixel_equality_required=False, diagnostic_not_finetuned_model=True,
        exposed_development_only=True, test64_payloads_read=0, automatic_retry=False,
        automatic_followup=False, quality_improvement_claimed=False, generalization_claimed=False)


def validate_plan(ref):
    plan = geometry.read(ref)
    need(plan == build_plan(), 'Exact155 frozen plan, inputs and selected operation')
    return plan


def strict_load071(runtime, named, plan, trained):
    """Original071 schema/tensor checks, without historical expected_plan recursion."""
    from . import train8_film_regularized071 as original
    from . import train66_delta_film032 as base032
    base032.assert_scope(runtime, named)
    geometry.checked(plan['checkpoint'])
    geometry.checked(plan['checkpoint_sidecar'])
    value = runtime.torch.load(geometry.path_for(plan['checkpoint']['path']), map_location='cpu', weights_only=True)
    expected_keys = {'schema', 'plan', 'updates', 'microsteps', 'backwards', 'trainable_state',
        'clean_G0', 'failed_parent', 'interface', 'motion_sidecars', 'candidate_ids',
        'eight_TRAIN_FiLM_regularized_trial', 'film_regularizer', 'controlled_loss_only_ablation',
        'quality_improvement_claimed', 'semantic_success_claimed', 'condition_causality_claimed',
        'generalization_claimed', 'automatic_resume_allowed'}
    training = geometry.read(PLAN071)
    need(set(value) == expected_keys and value['schema'] == original.CHECKPOINT
         and value['plan'] == PLAN071 and value['updates'] == value['microsteps'] == value['backwards'] == 1024
         and value['clean_G0'] is True and value['failed_parent'] is False
         and value['interface'] == training['interface'] == original.INTERFACE
         and value['motion_sidecars'] == original.motion_bindings(training)
         and value['candidate_ids'] == list(original.IDS)
         and value['eight_TRAIN_FiLM_regularized_trial'] is True
         and value['film_regularizer'] == original.FILM_REGULARIZER
         and value['controlled_loss_only_ablation'] is True
         and all(value[key] is False for key in ('quality_improvement_claimed', 'semantic_success_claimed',
            'condition_causality_claimed', 'generalization_claimed', 'automatic_resume_allowed'))
         and set(value['trainable_state']) == set(named) and len(named) == 264,
         'Full original071 final schema, no132/150 parent/partial checkpoint')
    need(original.hashes(value['trainable_state']) == trained['final_trainable_hashes']
         == plan['expected_loaded_trainable_hashes'], 'All264 actual071 final bytes')
    need(geometry.read(plan['checkpoint_sidecar']) == original.checkpoint_metadata(FINAL071, PLAN071,
        training, trained['final_trainable_hashes']), 'Original071 strict sidecar')
    with runtime.torch.no_grad():
        for name, param in named.items():
            tensor = value['trainable_state'][name]
            need(tensor.shape == param.shape and tensor.dtype == param.dtype and tensor.device.type == 'cpu'
                 and bool(tensor.isfinite().all()), 'Finite exact original071 tensor shape/dtype/device')
            param.copy_(tensor.to(param.device))
            param.grad = None
    need(original.hashes(named) == plan['expected_loaded_trainable_hashes'], 'Exact071 final264 reload')
    base032.assert_scope(runtime, named)


def controls(audit):
    return {key: audit[key] for key in PAIR_FIELDS}


def check_native(audit, row, condition_hash, arm):
    need(audit['schema'] == 'motion_delta_film031_actual_sampling_v1' and audit['status'] == 'completed'
         and controls(audit) == row['expected_pair_trace'] and audit['motion_delta_film031'] is True
         and audit['joint_trainable_tensors'] == 264 and audit['actual_condition_sha256'] == condition_hash
         and audit['weights_on'] is True and audit['delta_applied_to_uc_and_c'] is True
         and audit['heatmap_route'] is False and audit['hidden_time_gate'] is False
         and audit['UNet_calls'] == len(audit['timesteps']) == len(audit['step_noise_sha256']) == 46
         and audit['actual_film_site_count'] == len(audit['actual_film_site_traces']) == 184
         and audit['FaRL_gradient_norms'] == [] and audit['zero_correction_calls'] == 46
         and audit['trainables_and_callables_restored'] is True, 'Exact original031 native sampling controls')
    op = audit['operator155']
    need(op['arm'] == arm and op['c'] == C and op['formula'] == FORMULA
         and op['actual_site_calls'] == 184 and op['restored'] is True
         and op['registered_state_unchanged'] is True and set(op['vectors']) == {'64', '32', '16', '8'},
         'All actual155 site traces and scoped callable/parameter restoration')
    for entry in audit['actual_film_site_traces']:
        need(entry['operator155_arm'] == arm and entry['operator155_c'] == C
             and entry['operator155_coefficient_hashes'] == op['vectors'][entry['operator155_vector_key']]['hashes']
             and entry['operator155_bound_checked'] is (arm == 'bounded071'),
             'Every actual coefficient trace binds its full raw/effective vector')


def validate_ranges(report, *, complete=False):
    need(tuple((row['candidate_id'], row['arm']) for row in report['records'])
         == tuple((cid, arm) for cid in IDS for arm in ARMS), 'Fixed six pairs, no subset or replacement')
    need(0 <= report['actual_UNet'] <= 552 and 0 <= report['physical_UNet_rows'] <= 1104
         and 0 <= report['VAE_decodes'] <= 12 and 0 <= report['new_images'] <= 12
         and report['VAE_encodes'] == report['E_extractions'] == report['training_updates'] == report['backwards'] == 0,
         'Fixed155 zero-update/noE/noencode budget including failures')
    need(sum(row['actual_UNet'] for row in report['records']) == report['actual_UNet']
         and sum(row['VAE_decodes'] for row in report['records']) == report['VAE_decodes'], 'Per-attempt work reconciles')
    for row in report['records']:
        need(row['status'] in ('unattempted', 'attempted', 'generated', 'failed'), 'Explicit retained155 status')
        if row['status'] == 'generated':
            need(row['actual_UNet'] == 46 and row['VAE_decodes'] == 1 and row['native_controls_verified'] is True,
                 'Only exact46/1decode output is generated')
    if complete:
        need(all(row['status'] == 'generated' for row in report['records']) and report['new_images'] == 12
             and report['actual_UNet'] == 552 and report['physical_UNet_rows'] == 1104
             and report['VAE_decodes'] == 12 and report['paired_cases_verified'] == 6, 'All six real matched155 pairs')


def execute(plan_ref, output, *, root_authorized_source_sha):
    need(root_authorized_source_sha == source()['sha256']
         and {key: os.environ.get(key) for key in ENV} == ENV, 'Exact reviewed155 source and original three-env GPU0')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    need(out.parent == NS.resolve() and out.name.startswith(PREFIX) and not out.exists(), 'Exclusive155 run; no resume/retry')
    out.mkdir()
    geometry.save_new(out/'execution_plan.json', plan)
    report = dict(schema=TERMINAL, source=source(), operator=operator_source(), selection=SELECTION,
        plan=plan_ref, pid=os.getpid(), completed=False, started_utc=now(), budget=BUDGET,
        actual_UNet=0, physical_UNet_rows=0, VAE_decodes=0, VAE_encodes=0, new_images=0,
        E_extractions=0, training_updates=0, backwards=0, optimizer_created=False,
        teacher_payloads_read=False, checkpoint=FINAL071, checkpoint_load_exact=False,
        paired_cases_verified=0, frozen_exact=False, closure_completed=False, runtime_closed=False,
        formal_paired_controls_verified=False, records=[dict(candidate_id=cid, arm=arm,
            status='unattempted', actual_UNet=0, VAE_decodes=0) for cid in IDS for arm in ARMS],
        exposed_development_only=True, test64_payloads_read=0, automatic_retry=False,
        automatic_followup=False, diagnostic_not_finetuned_model=True,
        quality_improvement_claimed=False, generalization_claimed=False)
    runtime = torch = original = helpers = before = snapshot = flags = adapter_before = None
    named, conditions, condition_hashes, handles = {}, {}, {}, []
    prepared = prepared_hashes = rng_cpu = rng_cuda = None
    started = time.monotonic()
    try:
        import torch as torch_module
        from torchvision.utils import save_image
        from .motion_delta_film031.runtime import Runtime
        from .motion_delta_film031 import prepare as motion
        from . import train8_film_regularized071 as original_module
        from . import train66_region_sft025 as cached, training as helpers_module
        from .runtime import tensor_sha
        from .bounded_film155_operator import coefficient_operator, callable_snapshot, assert_restored
        from course.diffusion_sft_v1.resource import ResourceGuard
        torch, original, helpers = torch_module, original_module, helpers_module
        trained = geometry.read(TERMINAL071)
        runtime = Runtime(out/'runtime', geometry.read(plan['assets_plan'])['assets'], load_farl=False)
        need(type(runtime) is Runtime and type(runtime.guard) is ResourceGuard, 'Original031 Runtime and original Guard only')
        report.update(runtime_class=type(runtime).__module__+'.'+type(runtime).__qualname__,
            guard_class=type(runtime.guard).__module__+'.'+type(runtime.guard).__qualname__,
            original031_Runtime_used=True, actual119_Runtime_used=False)
        named = runtime.install_trainables(seed=20261030)
        need(len(named) == 264 and sum(p.numel() for p in named.values()) == 1280512
             and original.hashes(named) == plan['expected_initial_trainable_hashes'], 'CleanG0/exact264 installation')
        with runtime.guard.work('probe155_frozen_before', gpu_compute=False):
            before = helpers.fingerprint(runtime, named)
        need(before == plan['frozen_base_fingerprint'], 'Original frozenG0/VAE/text fingerprint')
        with torch.no_grad():
            for parameter in named.values():
                parameter.zero_()
                parameter.grad = None
        need(all(int(parameter.detach().count_nonzero()) == 0 for parameter in named.values()),
             'Clear all264 before one strict071 final load; no hidden parent tensors')
        strict_load071(runtime, named, plan, trained)
        report.update(checkpoint_load_exact=True, pre_load_all264_cleared=True,
            checkpoint_loader='NEW155 strict071 schema/tensor loader; old recursive expected_plan not called',
            loaded_trainable_hashes=original.hashes(named))
        snapshot = runtime._sample_snapshot()
        adapter_before = callable_snapshot(runtime.film_route.adapter)
        prepared = cached.load_prepared_B(runtime, plan['shared_native_B'])
        prepared_hashes = {key: tensor_sha(prepared[key]) for key in ('B', 'B_concat', 'B_latent', 'mask')}
        prepared_hashes.update({f'RNG_{key}': tensor_sha(prepared['rng_after_Blatent'][key]) for key in ('cpu', 'cuda')})
        for row in plan['records']:
            conditions[row['candidate_id']] = torch.from_numpy(motion.load_condition(row['motion_record'],
                plan['motion_normalization']).copy()).to(runtime.empty.device).detach()
        condition_hashes = {cid: tensor_sha(value) for cid, value in conditions.items()}
        need(condition_hashes == plan['expected_condition_tensor_hashes'], 'Six exact original own cached E tensors')
        def forbid_encode(module, args):
            report['VAE_encodes'] += 1
            raise ValueError('155 forbids VAE encode/newE/teacher RGB')
        def count_decode(module, args):
            report['VAE_decodes'] += 1
            need(report['VAE_decodes'] <= 12, 'Fixed155 decode budget')
        def count_unet(module, args):
            report['physical_UNet_rows'] += int(args[0].shape[0])
            need(runtime.unet_calls <= 552 and report['physical_UNet_rows'] <= 1104, 'Fixed155 UNet/physical-row budget')
        handles = [runtime.model.first_stage_model.encoder.register_forward_pre_hook(forbid_encode),
            runtime.model.first_stage_model.decoder.register_forward_pre_hook(count_decode),
            runtime.model.model.diffusion_model.register_forward_pre_hook(count_unet)]
        flags = original.runtime_flags(torch)
        rng_cpu, rng_cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
        with torch.random.fork_rng(devices=[0]):
            for index, row in enumerate(plan['records']):
                audits = {}
                cid = row['candidate_id']
                for arm_index, arm in enumerate(ARMS):
                    slot = report['records'][index*2+arm_index]
                    directory = out/cid/arm
                    directory.mkdir(parents=True)
                    calls, decodes = runtime.unet_calls, report['VAE_decodes']
                    slot['status'] = 'attempted'
                    runtime.sample_audit = None
                    op = None
                    try:
                        need(calls == (index*2+arm_index)*46, 'No hidden155 sampling calls')
                        with coefficient_operator(runtime.film_route.adapter, arm=arm) as op:
                            result = runtime.sample(prepared, conditions[cid], seed=0, weights_on=True)
                        audit = result['audit']
                        audit['operator155'] = op
                        save_image((result['output_tensor'][0]+1)/2, directory/'C.png')
                        slot['output'] = geometry.binding(directory/'C.png')
                        report['new_images'] += 1
                        check_native(audit, row, condition_hashes[cid], arm)
                        need(runtime.unet_calls-calls == 46 and report['VAE_decodes']-decodes == 1, 'Exact155 arm budget')
                        runtime._assert_sample_restored(snapshot)
                        assert_restored(runtime.film_route.adapter, adapter_before)
                        need(original.hashes(named) == plan['expected_loaded_trainable_hashes'], 'Same exact071264 after each arm')
                        audits[arm] = audit
                        slot.update(status='generated', native_controls_verified=True,
                            actual_condition_sha256=condition_hashes[cid], operator_restored=True)
                    except BaseException as error:
                        slot.update(status='failed', error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
                        raise
                    finally:
                        slot.update(actual_UNet=runtime.unet_calls-calls, VAE_decodes=report['VAE_decodes']-decodes)
                        if runtime.sample_audit is not None:
                            if op is not None:
                                runtime.sample_audit['operator155'] = op
                            geometry.save_new(directory/'audit.json', runtime.sample_audit)
                            slot['audit'] = geometry.binding(directory/'audit.json')
                a, b = (audits[arm] for arm in ARMS)
                need(controls(a) == controls(b) and a['actual_native_input_traces'] == b['actual_native_input_traces']
                     and a['actual_condition_sha256'] == b['actual_condition_sha256'],
                     'Same-runtime pair noise/timesteps/context/condition; later latent states may differ')
                for scale in ('64', '32', '16', '8'):
                    need(all(a['operator155']['vectors'][scale]['hashes'][name]
                             == b['operator155']['vectors'][scale]['hashes'][name] for name in ('raw_gamma', 'raw_beta')),
                         'Both arms use identical actual raw071 heads and parameters')
                report['paired_cases_verified'] += 1
        report['actual_UNet'] = runtime.unet_calls
        validate_ranges(report, complete=True)
        report['completed'] = True
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in reversed(handles):
            try:
                handle.remove()
            except BaseException as error:
                report.update(completed=False, hook_cleanup_error=str(error))
        if runtime is not None:
            report['actual_UNet'] = runtime.unet_calls
            try:
                if snapshot is not None:
                    runtime._assert_sample_restored(snapshot)
                if adapter_before is not None:
                    assert_restored(runtime.film_route.adapter, adapter_before)
                need(original.hashes(named) == plan['expected_loaded_trainable_hashes']
                     and all(p.grad is None for p in runtime.model.parameters()), 'Same071 tensors and no gradients')
                with runtime.guard.work('probe155_frozen_after', gpu_compute=False):
                    after = helpers.fingerprint(runtime, named)
                need(before == after == plan['frozen_base_fingerprint'], 'Original frozenG0/VAE/text unchanged')
                need(rng_cpu is not None and torch.equal(rng_cpu, torch.get_rng_state())
                     and torch.equal(rng_cuda, torch.cuda.get_rng_state(0))
                     and original.runtime_flags(torch) == flags and {key: os.environ.get(key) for key in ENV} == ENV,
                     'Sampling-scope RNG/flags/three-env restored')
                need(all(tensor_sha(value) == condition_hashes[cid] for cid, value in conditions.items()), 'Cached E tensors unchanged')
                need(prepared_hashes is not None and all(tensor_sha(prepared[key]) == prepared_hashes[key]
                     for key in ('B', 'B_concat', 'B_latent', 'mask')) and all(
                     tensor_sha(prepared['rng_after_Blatent'][key]) == prepared_hashes['RNG_'+key] for key in ('cpu', 'cuda')),
                     'Cached B tensors and cached RNG unchanged')
                for ref in plan['input_refs']:
                    geometry.checked(ref)
                report.update(frozen_exact=True, all_gradients_None=True, files_unchanged=True,
                    trainables_and_callables_restored=True, RNG_unchanged=True, closure_completed=True)
            except BaseException as error:
                report.update(completed=False, closure_error=type(error).__name__+': '+str(error), closure_traceback=traceback.format_exc())
            try:
                runtime.close()
                need(runtime.memory.restored, 'Original Runtime memory callable restoration')
                report['runtime_closed'] = True
            except BaseException as error:
                report.update(completed=False, runtime_close_error=type(error).__name__+': '+str(error))
        try:
            validate_ranges(report, complete=report['completed'])
            report['budget_ranges_verified'] = True
        except BaseException as error:
            report.update(completed=False, budget_error=type(error).__name__+': '+str(error))
        report['formal_paired_controls_verified'] = bool(report['completed'] and report['checkpoint_load_exact']
            and report['frozen_exact'] and report['closure_completed'] and report['runtime_closed']
            and report['paired_cases_verified'] == 6)
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic()-started,
            generated_attempts=sum(r['status'] == 'generated' for r in report['records']),
            failed_attempts=sum(r['status'] == 'failed' for r in report['records']),
            unattempted_attempts=sum(r['status'] == 'unattempted' for r in report['records']))
        manifest = dict(schema=MANIFEST, source=source(), operator=operator_source(), plan=plan_ref,
            completed=report['completed'], formal_paired_controls_verified=report['formal_paired_controls_verified'],
            diagnostic_not_finetuned_model=True, exposed_development_only=True, records=[dict(
                candidate_id=row['candidate_id'], sample_id=row['sample_id'], group_id=row['group_id'],
                split=row['split'], cohort=row['cohort'], A_display_only=row['A_display_only'], B=row['B'],
                arms={arm: copy.deepcopy(report['records'][i*2+j]) for j, arm in enumerate(ARMS)})
                for i, row in enumerate(plan['records'])])
        geometry.save_new(out/'image_manifest.json', manifest)
        report['image_manifest'] = geometry.binding(out/'image_manifest.json')
        geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--freeze-plan')
    group.add_argument('--execute', action='store_true')
    for name in ('plan', 'plan-sha', 'out', 'root-authorized-source-sha'):
        parser.add_argument('--'+name)
    args = parser.parse_args()
    if not args.freeze_plan and not args.execute:
        need(not any((args.plan, args.plan_sha, args.out, args.root_authorized_source_sha)), '155 default source metadata only')
        need('torch' not in sys.modules, 'Default155 must not import Torch')
        print(json.dumps(dict(prepared_only=True, source=source(), operator=operator_source(),
            selection=SELECTION, candidate_ids=IDS, arms=ARMS, c=C, formula=FORMULA, budget=BUDGET,
            actual_inputs_read=False, Torch_imported=False, models_loaded=0, automatic_followup=False)))
        return 0
    need(args.root_authorized_source_sha == source()['sha256'], 'Exact separately Root-reviewed155 source')
    if args.freeze_plan:
        need(not any((args.plan, args.plan_sha, args.out)), 'CPUfreeze has no GPUexecute arguments')
        plan = build_plan()
        path = geometry.path_for(args.freeze_plan)
        need(path.name == 'plan.json' and path.parent.parent == NS.resolve()
             and path.parent.name.startswith(PREFIX) and not path.parent.exists(), 'Exclusive155 CPU plan')
        path.parent.mkdir()
        geometry.save_new(path, plan)
        print(json.dumps(dict(frozen=True, plan=geometry.binding(path), models_loaded=0, Torch_imported=False)))
        return 0
    need(all((args.plan, args.plan_sha, args.out)), 'Explicit exact155 plan and new output required')
    report, ref = execute(dict(path=args.plan, sha256=args.plan_sha), args.out,
        root_authorized_source_sha=args.root_authorized_source_sha)
    print(json.dumps(dict(terminal=ref, completed=report['completed'], generated=report['new_images'],
        actual_UNet=report['actual_UNet'], updates=0, automatic_followup=False)))
    return 0 if report['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
