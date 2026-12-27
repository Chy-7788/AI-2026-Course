"""Paired native/course controls for one genuine CLFA-direction checkpoint.

Default inspection loads no models. Only root may explicitly execute sampling.
Both arms evaluate the same final weights; they are not two training routes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new, sha
from .evaluation_sources import NAMESPACE, SANITY_IDS, validate_sources
from . import native_reproduction

PROTOCOL_SCHEMA = 'clfa_direction_paired_two_arm_evaluation_protocol_v1'
TERMINAL_SCHEMA = 'clfa_direction_paired_evaluation_terminal_v1'
RECEIPT_SCHEMA = 'clfa_direction_actual_paired_sampling_receipt_v1'
ARMS = ('native_FaRL_on', 'course_E_only')
NATIVE_REF = dict(path=str(ROOT / 'outputs/course/clfa_direction_v1/editB_refA_LP003_run001/terminal_report.json'),
                  sha256='167ef68e6e890bddaf56a39f501922fce9d74b33ee2a4015e5bdec487a89c5ef')
NATIVE_OUTPUT_SHA = '2752104e511c28a7c938ec0f46e781fcf2ad0f16d3724ab6ce213bd5e8b8c59c'
PAIR_KEYS = ('seed', 'FaRL_on', 'B_concat_sha256', 'B_latent_sha256', 'mask_sha256',
             'empty_text_sha256', 'source_B_tensor_sha256', 'target_A_tensor_sha256',
             'initial_noise_sha256', 'initial_latent_sha256', 'step_noise_sha256',
             'timesteps', 'CFG', 'eta', 'hard_sampler_projection', 'final_B_pasteback')


def trainer():
    from . import training
    return training


def code_bindings():
    return {**trainer().code_bindings(), **{name: binding(ROOT / name) for name in (
        'course/clfa_direction_sft_v1/evaluate.py',
        'course/clfa_direction_sft_v1/evaluation_sources.py')}}


def training_rows(plan):
    return read_bound(plan['teacher_manifest'])['records']


def expected_protocol(training_plan_ref, sources_ref, preflight_ref=None):
    plan = trainer().validate_plan(training_plan_ref)
    document = validate_sources(sources_ref)
    rows = document['records']; train = training_rows(plan)
    train_ids = {r['sample_id'] for r in train}; train_groups = {r['group_id'] for r in train}
    if document['stage'] == 'sanity':
        require([r['candidate_id'] for r in rows] == SANITY_IDS
                and all(r['sample_id'] in train_ids for r in rows),
                'Sanity must use the four declared actual TRAIN sources')
        old = read_bound(NATIVE_REF)
        require(old['completed'] is True and old['source_B'] == rows[0]['B']
                and old['target_A'] == rows[0]['A'] and old['output']['sha256'] == NATIVE_OUTPUT_SHA,
                'Exact genuine old same-A/B native pilot required')
        require(preflight_ref is not None, 'Bind the genuine completed preflight reproduction before freezing sanity evaluation')
        trainer().validate_preflight(preflight_ref)
        preflight = read_bound(preflight_ref)
        reproduction_ref = preflight['native003_G0_reproduction']
        reproduction = read_bound(reproduction_ref)
        require(reproduction.get('schema') == native_reproduction.SCHEMA
                and reproduction.get('completed') is True and reproduction.get('actual_training_updates') == 0
                and reproduction.get('E_enabled') is False and reproduction.get('LoRA_enabled') is False
                and reproduction.get('source_B') == rows[0]['B'] and reproduction.get('target_A') == rows[0]['A']
                and reproduction.get('original_output', {}).get('sha256') == NATIVE_OUTPUT_SHA
                and reproduction.get('numerically_equivalent_to_original') is True
                and reproduction.get('trace_exact_to_failed001') is True
                and reproduction.get('original_native_noise_logs_available') is False
                and reproduction.get('UNet_forwards') == reproduction.get('FaRL_gradient_calls') == 46,
                'Genuine numeric-equivalent zero-update same-A/B preflight native003 replay required')
        require(sha(reproduction['output']['path']) == reproduction['output']['sha256'],
                'Actual preflight native003 image bytes changed')
        audit_sampling(read_bound(reproduction['audit']), arm='native_FaRL_on', role='G0')
        arms = list(ARMS); native = NATIVE_REF
    else:
        require(not train_ids.intersection(r['sample_id'] for r in rows)
                and not train_groups.intersection(r['group_id'] for r in rows),
                'Final source/group overlaps current training')
        arms = ['course_E_only']; native = None; reproduction_ref = None
    distinct_B = len({r['B']['sha256'] for r in rows})
    new_samples = (2 * len(rows) - 1 if 'native_FaRL_on' in arms else 0) + distinct_B + len(rows)
    return dict(schema=PROTOCOL_SCHEMA, frozen=True, training_plan=training_plan_ref,
        sources=sources_ref, stage=document['stage'], records=rows, arms=arms,
        roles=['G0', 'G1'], seed=0, requested_DDIM_steps=45, actual_DDIM_steps=46,
        CFG=0., eta=1., empty_text=True,
        native_B_mask=dict(excluded_masks=[3], dilation_kernel=7),
        initial_latent='native-order cached full-B VAE latent q_sample at999',
        course_A_input='only detached frozen E63; no A image passed to runtime or sampler',
        native_A_input='same prepared512 full A through frozen FaRL only; possible identity information',
        E_CFG_rows='identical source E on uc/c; G0 E and LoRA both disabled; G1 both enabled',
        all_arms_same_final_checkpoint=True, two_training_routes=False,
        primary_comparison='course_E_only: matched FaRL-off G0/G1, frozen E is the only A condition',
        additional_comparison='native_FaRL_on: matched G0/G1 with full-A FaRL; not pure nonidentity E',
        original_native_G0_is_additional_reference=True,
        pair_fields=list(PAIR_KEYS), native_reference=native,
        preflight_report=preflight_ref, native003_preflight_reproduction=reproduction_ref,
        native003_new_reproduction_required=False,
        native003_original_output_sha256=NATIVE_OUTPUT_SHA if native else None,
        native003_reused_output=reproduction['output'] if native else None,
        native003_numerical_reproduction_policy=plan['native_reproduction_policy'] if native else None,
        old_native_noise_logs_exist=False,
        already_executed_preflight_reproduction_UNet_calls=46 if native else 0,
        new_reproduction_UNet_calls=0,
        course_G0_reuse='one actual sampled G0 per exact B bytes/seed/protocol within this execution only',
        maximum_new_sampling_images=new_samples, maximum_sampling_UNet_calls=46 * new_samples,
        fresh_reload_UNet_calls=2 * len(arms),
        fixed_source_count=4, fixed_comparison_count=len(rows) * len(arms),
        source_order=[r['candidate_id'] for r in rows], LP003_first=(document['stage'] == 'sanity'),
        historical_exposure_disclosed=True, pristine_test_claimed=False,
        test64_pixels_read=False, replacements_allowed=False,
        numerical_scoring=False, native_AI_reviews_before_any_future_numeric_scoring=True,
        quality_improvement_claimed=False, automatic_followup=False, code=code_bindings())


def validate_protocol(reference):
    value = read_bound(reference)
    require(value.get('schema') == PROTOCOL_SCHEMA
            and value == expected_protocol(value['training_plan'], value['sources'], value['preflight_report']),
            'Exact frozen code/source/training/input protocol changed')
    return value


def audit_sampling(audit, *, arm, role):
    farl = arm == 'native_FaRL_on'; on = role == 'G1'
    require(audit.get('schema') == 'clfa_direction_actual_sampling_v1'
            and audit['FaRL_on'] is farl and audit['weights_on'] is on
            and audit['E_applied_to_uc_and_c'] is on
            and audit['A_RGB_reads'] == int(farl) and audit['A_RGB_to_UNet'] is False
            and audit['A_VAE_encodes'] == 0 and audit['UNet_calls'] == 46
            and len(audit['step_noise_sha256']) == len(audit['timesteps']) == 46
            and audit['CFG'] == 0. and audit['eta'] == 1.
            and audit['hard_sampler_projection'] is False and audit['final_B_pasteback'] is False,
            'Actual sampling arm/CFG/input/step scope differs')
    require(all(isinstance(x, str) and len(x) == 64 for x in audit['step_noise_sha256']),
            'All46 actual sampling noises must be recorded')
    require(len(audit['FaRL_gradient_norms']) == (46 if farl else 0)
            and audit['zero_correction_calls'] == (0 if farl else 46)
            and len(audit['actual_E_site_traces']) == (92 if on else 0),
            'Actual FaRL/E site counts differ')
    if not farl:
        require(audit['target_A_tensor_sha256'] is None,
                'Course arm must not receive a full A target')
    if on:
        require(all(r['actual_captured_E_row_sha256'] == [audit['E_sha256']] * 2
                    for r in audit['actual_E_site_traces']),
                'G1 E must reach both actual CFG0 rows at both sites')


def paired(G0, G1):
    if G0.get('status') != 'generated' or G1.get('status') != 'generated':
        return False
    return all(G0['audit'][key] == G1['audit'][key] for key in PAIR_KEYS)


def fresh_reload(runtime, state, checkpoint_ref, training_terminal_ref, plan, out):
    from .runtime import tensor_sha
    require(state.get('actual_updates') == 256 and state.get('microsteps') == 1024
            and state.get('final_checkpoint_eligible') is True and state.get('preflight_only') is False
            and type(state.get('producer_pid')) is int and state['producer_pid'] > 0
            and state['producer_pid'] != os.getpid(), 'Genuine final checkpoint from another process required')
    replay = state['replay']; cid = replay['candidate_id']
    terminal = read_bound(training_terminal_ref)
    prepared_manifest = read_bound(terminal['prepared_cache_manifest'])
    provenance = next(r for r in prepared_manifest['records'] if r['candidate_id'] == cid)
    source = next(r for r in plan['records'] if r['candidate_id'] == cid)
    B = runtime.prepare_B({'image': source['Brow']['image']})
    E = runtime.prepare_E(provenance['motion_only'])
    require(tensor_sha(B['B_concat']) == provenance['B_concat_sha256'] == replay['B_concat_sha256']
            and tensor_sha(E) == provenance['E63_sha256'] == replay['E63_sha256'],
            'Actual final replay E/native B cache differs')
    cache = dict(B_concat=B['B_concat'], E63=E)
    before = runtime.unet_calls; predictions = {}
    with runtime.guard.work('two_actual_fresh_reload_predictions'), runtime.torch.no_grad():
        for field, on in (('prediction', True), ('reference', False)):
            actual = trainer().predict(runtime, cache, replay['state'].to(runtime.empty.device),
                                       replay['timestep'].to(runtime.empty.device), weights_on=on).cpu()
            require(runtime.torch.equal(actual, replay[field]), 'Fresh-process actual checkpoint prediction differs')
            predictions[field] = tensor_sha(actual)
    require(runtime.unet_calls - before == 2, 'Exactly two actual fresh replay UNet calls required')
    report = dict(schema='clfa_direction_actual_fresh_reload_v1', completed=True,
        checkpoint=checkpoint_ref, training_terminal=training_terminal_ref,
        actual_prepared_cache=terminal['prepared_cache_manifest'], candidate_id=cid,
        E63_sha256=tensor_sha(E), B_concat_sha256=tensor_sha(B['B_concat']),
        actual_UNet_calls=2, predictions=predictions, trained_and_raw_G0_bitexact=True,
        A_RGB_read=False, optimizer_updates=0, quality_improvement_claimed=False)
    save_new(out / 'fresh_reload_report.json', report)
    return binding(out / 'fresh_reload_report.json')


def sample_protocol(protocol_ref, checkpoint_ref, training_terminal_ref, out):
    protocol = validate_protocol(protocol_ref); training = trainer()
    plan = training.validate_plan(protocol['training_plan'])
    training_terminal = training.validate_completed_training(training_terminal_ref, checkpoint_ref, protocol['training_plan'])
    if protocol['preflight_report'] is not None:
        require(training_terminal['preflight_terminal'] == training.validate_preflight(protocol['preflight_report']),
                'Evaluation must reuse the same genuine preflight used by this training')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Only root may execute GPU0')
    out = Path(out).resolve()
    require(out.parent == NAMESPACE.resolve(), 'Exclusive new evaluation namespace required')
    out.mkdir(exist_ok=False)
    slots = [dict(arm=arm, candidate_id=row['candidate_id'], sample_id=row['sample_id'],
                  G0=dict(status='unattempted'), G1=dict(status='unattempted'))
             for arm in protocol['arms'] for row in protocol['records']]
    report = dict(schema=TERMINAL_SCHEMA, completed=False, protocol=protocol_ref,
        checkpoint=checkpoint_ref, training_terminal=training_terminal_ref,
        started_utc=datetime.now(timezone.utc).isoformat(), records=slots, actual_new_samples=0,
        actual_sampling_UNet_calls=0, numerical_scoring=False, optimizer_updates=0,
        actual_fresh_reload_UNet_calls=0, fresh_reload_reports=[],
        models_loaded=False, GPU_used=False, failures_replaced=False, test64_pixels_read=False,
        same_G1_weights_for_both_arms=True, quality_improvement_claimed=False)
    save_new(out / 'execution_plan.json', report)
    started = time.monotonic(); runtime = None; all_named_hashes = None
    try:
        from .runtime import Runtime, tensor_sha
        from torchvision.utils import save_image
        for arm in protocol['arms']:
            arm_dir = out / arm; arm_dir.mkdir()
            runtime = Runtime(arm_dir / 'runtime', plan['assets'], load_farl=(arm == 'native_FaRL_on'))
            report.update(models_loaded=True, GPU_used=True)
            named = training.install_trainables(runtime, plan['normalization'])
            state = training.reload_checkpoint(runtime, named, checkpoint_ref, protocol['training_plan'])
            before_fresh_calls = runtime.unet_calls
            try:
                fresh_ref = fresh_reload(runtime, state, checkpoint_ref, training_terminal_ref, plan, arm_dir)
                report['fresh_reload_reports'].append(fresh_ref)
            finally:
                report['actual_fresh_reload_UNet_calls'] += runtime.unet_calls - before_fresh_calls
            named_hashes = {k: tensor_sha(v) for k, v in named.items()}
            require(len(named_hashes) == 266 and (all_named_hashes is None or all_named_hashes == named_hashes),
                    'Both evaluation arms must load exactly the same266 G1 tensors')
            all_named_hashes = named_hashes
            course_baselines = {}
            for row in protocol['records']:
                slot = next(r for r in slots if r['arm'] == arm and r['candidate_id'] == row['candidate_id'])
                prepared = runtime.prepare_B({'image': row['B']})
                E = runtime.prepare_E(row['motion_only'])
                for role in ('G0', 'G1'):
                    directory = arm_dir / row['candidate_id'] / role
                    directory.mkdir(parents=True)
                    preflight_reuse = arm == 'native_FaRL_on' and role == 'G0' and row['candidate_id'] == 'LP32_003'
                    reuse = arm == 'course_E_only' and role == 'G0' and row['B']['sha256'] in course_baselines
                    if preflight_reuse:
                        original = read_bound(protocol['native003_preflight_reproduction'])
                        audit = read_bound(original['audit'])
                        require(audit['B_concat_sha256'] == tensor_sha(prepared['B_concat'])
                                and audit['B_latent_sha256'] == tensor_sha(prepared['B_latent'])
                                and audit['mask_sha256'] == tensor_sha(prepared['mask']),
                                'Preflight native baseline requires exact current B preparation')
                        actual = dict(schema=RECEIPT_SCHEMA, candidate_id=row['candidate_id'], sample_id=row['sample_id'],
                            arm=arm, role=role, status='generated', B=row['B'], A_reference=row['A'],
                            output=original['output'], audit=audit, sampling_executed_here=False,
                            reused_preflight_reproduction=protocol['native003_preflight_reproduction'],
                            protocol=protocol_ref, evaluation_optimizer_updates=0)
                    elif reuse:
                        baseline = course_baselines[row['B']['sha256']]
                        require(baseline['audit']['B_concat_sha256'] == tensor_sha(prepared['B_concat'])
                                and baseline['audit']['B_latent_sha256'] == tensor_sha(prepared['B_latent'])
                                and baseline['audit']['mask_sha256'] == tensor_sha(prepared['mask']),
                                'Shared course baseline requires the exact same B preparation')
                        actual = {**baseline, 'candidate_id': row['candidate_id'], 'sample_id': row['sample_id'],
                                  'sampling_executed_here': False, 'reused_receipt': baseline['receipt']}
                        actual.pop('receipt', None)
                    else:
                        actual = dict(schema=RECEIPT_SCHEMA, candidate_id=row['candidate_id'],
                            sample_id=row['sample_id'], arm=arm, role=role, status='attempted',
                            B=row['B'], motion_only=row['motion_only'], prepared_B=prepared['receipt'],
                            A_reference=row['A'] if arm == 'native_FaRL_on' else None,
                            checkpoint=checkpoint_ref, protocol=protocol_ref,
                            sampling_executed_here=True, evaluation_optimizer_updates=0)
                        slot[role] = actual
                        before_calls = runtime.unet_calls
                        runtime.sample_audit = None
                        try:
                            result = runtime.sample(prepared, E, seed=0, weights_on=(role == 'G1'),
                                                    farl_target=row['A'] if arm == 'native_FaRL_on' else None)
                            image = directory / 'C.png'
                            save_image((result['output_tensor'][0] + 1) / 2, image)
                            actual.update(output=binding(image), audit=result['audit'])
                            report['actual_new_samples'] += 1
                            audit_sampling(result['audit'], arm=arm, role=role)
                            actual['status'] = 'generated'
                        except BaseException as error:
                            actual.update(status='failed', error=type(error).__name__ + ': ' + str(error),
                                          traceback=traceback.format_exc())
                            if runtime.sample_audit is not None:
                                actual['audit'] = runtime.sample_audit
                            save_new(directory / 'receipt.json', actual)
                            slot[role] = dict(**actual, receipt=binding(directory / 'receipt.json'))
                            raise
                        finally:
                            report['actual_sampling_UNet_calls'] += runtime.unet_calls - before_calls
                    save_new(directory / 'receipt.json', actual)
                    slot[role] = dict(**actual, receipt=binding(directory / 'receipt.json'))
                    if arm == 'course_E_only' and role == 'G0' and not reuse:
                        course_baselines[row['B']['sha256']] = slot[role]
                    print(json.dumps(dict(arm=arm, candidate_id=row['candidate_id'], role=role,
                                          status=slot[role]['status'], receipt=slot[role]['receipt']),
                                     ensure_ascii=False), flush=True)
                slot['paired'] = paired(slot['G0'], slot['G1'])
                require(slot['paired'], 'Actual G0/G1 mask/noise/init/text/reference differs')
            runtime.check_frozen()
            require(all(tensor_sha(v) == named_hashes[k] and v.grad is None for k, v in named.items()),
                    'Sampling changed the same266 G1 tensors')
            runtime.close(); runtime = None
        require(report['actual_new_samples'] <= protocol['maximum_new_sampling_images']
                and report['actual_sampling_UNet_calls'] <= protocol['maximum_sampling_UNet_calls']
                and report['actual_fresh_reload_UNet_calls'] == protocol['fresh_reload_UNet_calls'],
                'Actual finite evaluation budget exceeded')
        report['completed'] = all(r.get('paired') is True for r in slots)
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__ + ': ' + str(error),
                      traceback=traceback.format_exc())
    finally:
        if runtime is not None:
            try: runtime.close()
            except BaseException as error: report.update(completed=False, cleanup_error=str(error))
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
            generated_slots=sum(r[k].get('status') == 'generated' for r in slots for k in ('G0', 'G1')),
            failed_slots=sum(r[k].get('status') == 'failed' for r in slots for k in ('G0', 'G1')),
            unattempted_slots=sum(r[k].get('status') == 'unattempted' for r in slots for k in ('G0', 'G1')))
        save_new(out / 'terminal_report.json', report)
    return report


def audit_terminal(reference, protocol_ref):
    protocol = validate_protocol(protocol_ref); terminal = read_bound(reference)
    require(terminal.get('schema') == TERMINAL_SCHEMA and terminal.get('protocol') == protocol_ref,
            'Exact current evaluation terminal required')
    trainer().validate_completed_training(terminal['training_terminal'], terminal['checkpoint'], protocol['training_plan'])
    expected = [(arm, r['candidate_id'], r['sample_id']) for arm in protocol['arms'] for r in protocol['records']]
    require([(r['arm'], r['candidate_id'], r['sample_id']) for r in terminal['records']] == expected,
            'Keep every frozen case/arm in order, including failures')
    valid_pairs = 0; new_samples = 0; calls = 0
    for record in terminal['records']:
        for role in ('G0', 'G1'):
            receipt = record[role]
            if receipt.get('receipt'):
                actual = read_bound(receipt['receipt'])
                require(actual == {k: v for k, v in receipt.items() if k != 'receipt'},
                        'Actual per-arm receipt bytes differ from terminal')
            if receipt.get('output'):
                require(sha(receipt['output']['path']) == receipt['output']['sha256'], 'Actual image changed')
                if receipt.get('sampling_executed_here'):
                    new_samples += 1
            if receipt.get('sampling_executed_here') and receipt.get('audit'):
                calls += receipt['audit']['UNet_calls']
            if receipt.get('status') == 'generated':
                audit_sampling(receipt['audit'], arm=record['arm'], role=role)
                if role == 'G1':
                    require(receipt['checkpoint'] == terminal['checkpoint'], 'G1 images must use the same final checkpoint')
        valid_pairs += int(paired(record['G0'], record['G1']))
    require(terminal['actual_new_samples'] == new_samples
            and terminal['actual_sampling_UNet_calls'] >= calls
            and terminal['actual_sampling_UNet_calls'] <= protocol['maximum_sampling_UNet_calls'],
            'Actual generation/call ledger or frozen budget differs')
    if terminal.get('completed') is True:
        require(valid_pairs == protocol['fixed_comparison_count'] and terminal['actual_sampling_UNet_calls'] == calls,
                'Completed evaluation requires all frozen trace-matched pairs')
        require(terminal['actual_fresh_reload_UNet_calls'] == protocol['fresh_reload_UNet_calls']
                and len(terminal['fresh_reload_reports']) == len(protocol['arms']), 'Both actual fresh reload controls required')
    for ref in terminal['fresh_reload_reports']:
        fresh = read_bound(ref)
        require(fresh.get('schema') == 'clfa_direction_actual_fresh_reload_v1'
                and fresh.get('completed') is True and fresh.get('actual_UNet_calls') == 2
                and fresh.get('checkpoint') == terminal['checkpoint']
                and fresh.get('training_terminal') == terminal['training_terminal']
                and fresh.get('trained_and_raw_G0_bitexact') is True,
                'Actual same-checkpoint fresh replay receipt required')
    return dict(ledger_valid=True, valid=(terminal['completed'] is True and valid_pairs == protocol['fixed_comparison_count']),
                completed=terminal['completed'], stage=protocol['stage'],
                fixed_comparison_count=protocol['fixed_comparison_count'], valid_pairs=valid_pairs,
                actual_new_samples=new_samples, actual_sampling_UNet_calls=terminal['actual_sampling_UNet_calls'],
                models_loaded=False, GPU_used=False, metrics_computed=False,
                numeric_score_gate_satisfied=False, two_frozen_native_reviews_not_checked_here=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'training-plan', 'sources', 'checkpoint', 'training-terminal', 'preflight', 'audit-terminal'):
        parser.add_argument('--' + name); parser.add_argument('--' + name + '-sha256')
    parser.add_argument('--freeze-protocol-out'); parser.add_argument('--out')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    def ref(name):
        value = getattr(args, name.replace('-', '_')); digest = getattr(args, name.replace('-', '_') + '_sha256')
        require(value and digest, 'Explicit actual path/SHA required for ' + name)
        return dict(path=str(Path(value).resolve()), sha256=digest)
    if not args.execute:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.freeze_protocol_out:
        protocol = expected_protocol(ref('training-plan'), ref('sources'), ref('preflight') if args.preflight else None)
        out = Path(args.freeze_protocol_out).resolve()
        require(out.parent == NAMESPACE.resolve(), 'Exclusive protocol namespace required')
        out.mkdir(exist_ok=False); save_new(out / 'plan.json', protocol)
        print(json.dumps(dict(protocol=binding(out / 'plan.json'), models_loaded=False, GPU_used=False,
                              sampling_executed=False, metrics_computed=False), ensure_ascii=False)); return
    protocol_ref = ref('protocol'); protocol = validate_protocol(protocol_ref)
    if args.audit_terminal:
        require(not args.execute, 'Terminal audit is read-only CPU inspection')
        print(json.dumps(audit_terminal(ref('audit-terminal'), protocol_ref), ensure_ascii=False)); return
    if not args.execute:
        print(json.dumps(dict(valid=True, stage=protocol['stage'], arms=protocol['arms'],
            new_sampling_budget=protocol['maximum_new_sampling_images'], models_loaded=False,
            GPU_used=False, sampling_executed=False, metrics_computed=False), ensure_ascii=False)); return
    require(args.out, 'Exclusive actual sampling output required')
    done = sample_protocol(protocol_ref, ref('checkpoint'), ref('training-terminal'), args.out)
    print(json.dumps(dict(completed=done['completed'], actual_new_samples=done['actual_new_samples'],
                          actual_sampling_UNet_calls=done['actual_sampling_UNet_calls']), ensure_ascii=False))
    raise SystemExit(0 if done['completed'] else 1)


if __name__ == '__main__':
    main()
