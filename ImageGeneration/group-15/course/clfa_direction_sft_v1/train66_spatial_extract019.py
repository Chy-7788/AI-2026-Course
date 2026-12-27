"""Prepared E-only extraction: 64 new conditions plus two unchanged caches.

Nothing executes automatically. A real run needs a separately frozen plan,
root's reviewed bounded full-distribution trial and explicit source SHA.
Only frozen LivePortrait M/stitching run; no SD2, VAE or LP RGB networks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry

ROOT = geometry.ROOT
NS = geometry.NS
READINESS = dict(path='outputs/course/clfa_direction_sft_v1/LP66_spatial_train_metadata_readiness018_CPU001/manifest.json',
                 sha256='1e3e1328e948ef798a709513880995f26c64324d0e15f97994245e8a85e87c80')
GEOMETRY_SHA = '7bb93ca4c73ba38946641e5c6b31df7534f83736a8c801ab4fcd84f4bc3d0b1a'
SCHEMA = 'train66_spatial_extract019_plan_v1'
TERMINAL = 'train66_spatial_extract019_terminal_v1'
MANIFEST = 'train66_spatial_extract019_actual_manifest_v1'
REUSED_IDS = ('LP32_003', 'LP32_005')
BUDGET = dict(A_M_forwards=64, B_M_forwards=1, M_forwards=65, stitching_forwards=64,
              new_conditions=64, reused_conditions=2, total_conditions=66,
              SD2_UNet=0, VAE=0, appearance=0, warp=0, LP_RGB_generator=0,
              optimizer=0, training_updates=0, sampling=0, new_teacher_images=0)


def expected_plan():
    ready = geometry.read(READINESS)
    geometry.need(ready['schema'] == 'train66_spatial_metadata_readiness018_v1'
        and ready['completed'] is True and ready['teacher_count'] == 66
        and ready['B_counts'] == {'B00': 35, 'B01': 31}
        and ready['planned_remaining_E_budget'] == dict(A_M_forwards=64, B_M_forwards=1,
            stitching_forwards=64, reused_conditions=2), 'Only the actual root-created66 readiness index')
    geometry.checked(ready['source'])
    terminal = geometry.read(ready['actual_two_motion_terminal'])
    old = geometry.read(ready['actual_two_motion_manifest'])
    reference = geometry.read(terminal['plan'])
    geometry.need(terminal['completed'] is True and terminal['frozen_unchanged'] is True
        and geometry.checked(terminal['manifest']) == geometry.checked(ready['actual_two_motion_manifest'])
        and reference['LP_commit'] == geometry.COMMIT
        and geometry.binding(geometry.__file__)['sha256'] == GEOMETRY_SHA,
        'Reuse completed006 extraction, exact frozen M/S and geometry')
    old_rows = {r['candidate_id']: r for r in old['records']}
    geometry.need(set(old_rows) == set(REUSED_IDS), 'Only two existing formal map caches may be reused')
    B_records = ready['B_records']
    geometry.need(set(B_records) == {'B00', 'B01'}
        and B_records['B00']['frozen_M_template'] is None
        and B_records['B01']['frozen_M_template'] == geometry.checked(terminal['B_template']['file'])
        and B_records['B01']['B_crop']['crop256'] == geometry.checked(reference['shared_B_crop']['crop256'])
        and B_records['B01']['B_crop']['M_o2c'] == reference['shared_B_crop']['M_o2c'],
        'New B00 M extraction and unchanged B01 template required')
    for b_id, row in B_records.items():
        geometry.need(row['b_id'] == b_id, 'B template identity changed')
        geometry.inspect_crop(row['B_crop'])
        context = geometry.read(row['native_B_receipt'])
        geometry.need(geometry.checked(context['condition']) == row['native_B_condition']
            and geometry.checked(context['B_input']) == row['B_crop']['input'], 'Own native B/context binding')
    cases = []
    for row in ready['records']:
        cid, b_id = row['candidate_id'], row['b_id']
        geometry.need(row['split'] == 'train' and row['B_crop'] == B_records[b_id]['B_crop'],
                      'TRAIN only with each actual own B affine')
        geometry.inspect_crop(row['A_crop'])
        geometry.checked(row['teacher_receipt'])
        reused = row['actual_motion_condition']
        geometry.need(row['E_extraction_required'] is (cid not in REUSED_IDS), 'Exact64 new/two reused condition split')
        if reused is not None:
            geometry.need(reused == old_rows[cid] and reused['sample_id'] == row['sample_id']
                and b_id == 'B01', 'Reuse only exact original source/B/map bindings')
            geometry.load_condition(reused)
        cases.append({key: row[key] for key in ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id',
            'A_crop', 'B_crop', 'native_B_receipt', 'actual_motion_condition', 'E_extraction_required')})
    geometry.need(len(cases) == len({r['candidate_id'] for r in cases}) == 66
        and len({r['sample_id'] for r in cases}) == len({r['group_id'] for r in cases}) == 66
        and Counter(r['b_id'] for r in cases if r['E_extraction_required']) == {'B00': 35, 'B01': 29},
        'Preserve all66 sources and actual35/29 remaining B allocation')
    code = {name: geometry.checked(ref) for name, ref in reference['code'].items()
            if name.startswith('third_party/LivePortrait/') or name in (
                'course/clfa_direction_sft_v1/lp_spatial_condition006/prepare.py',
                'course/diffusion_sft_v1/resource.py')}
    code['course/clfa_direction_sft_v1/train66_spatial_extract019.py'] = geometry.binding(__file__)
    return dict(schema=SCHEMA, frozen=True, source=geometry.binding(__file__), code=code,
        readiness=geometry.checked(READINESS), reference_plan=geometry.checked(terminal['plan']),
        original_two_manifest=geometry.checked(ready['actual_two_motion_manifest']),
        original_two_terminal=geometry.checked(ready['actual_two_motion_terminal']),
        B01_template=geometry.checked(terminal['B_template']['file']),
        B01_template_arrays=terminal['B_template']['arrays'], B_records=B_records, cases=cases,
        motion_weights={name: geometry.checked(ref) for name, ref in reference['motion_weights'].items()},
        M_config=reference['M_config'], stitching_config=reference['stitching_config'],
        LP_commit=reference['LP_commit'], coordinates=reference['coordinates'],
        expression_mask=reference['expression_mask'], formal_A_export=reference['formal_A_export'],
        discarded_A_fields=reference['discarded_A_fields'], budget=BUDGET,
        cache_storage='Four formal map pyramids plus point/geometry receipts; B512 heatmaps are computed but not duplicated on disk',
        execution_requires_root_reviewed_bounded_full_distribution_trial=True,
        pilot_numeric_and_visual_failures_are_not_relabelled=True,
        no_teacher_RGB_or_latent_loaded=True, no_old_unbound_motion_condition=True,
        optical_calibration_proved=False, identity_independence_proved=False,
        test_or_val_used=False, automatic_execution=False, automatic_followup=False,
        failed_cases_retained=True, replacement_or_retry=False, quality_improvement_claimed=False)


def validate_plan(ref):
    plan = geometry.read(ref)
    geometry.need(plan == expected_plan(), 'Frozen66 extraction inputs/code/geometry changed')
    return plan


def validate_manifest(manifest_ref, terminal_ref):
    manifest = geometry.read(manifest_ref)
    terminal = geometry.read(terminal_ref)
    geometry.need(manifest['schema'] == MANIFEST and terminal['schema'] == TERMINAL
        and terminal['completed'] is True and terminal['frozen_unchanged'] is True
        and terminal['all_gradients_None'] is True
        and geometry.checked(terminal['manifest']) == geometry.checked(manifest_ref)
        and geometry.path_for(manifest['final_execution_terminal_path']) == geometry.path_for(terminal_ref['path'])
        and terminal['A_M_forwards'] == 64 and terminal['B_M_forwards'] == 1
        and terminal['M_forwards'] == 65 and terminal['stitching_forwards'] == 64
        and terminal['new_conditions'] == 64 and terminal['reused_conditions'] == 2,
        'Only genuinely completed frozen65M/64S extraction with64new/two reused')
    plan = validate_plan(manifest['plan'])
    geometry.need(terminal['plan'] == manifest['plan'] and len(manifest['records']) == 66
        and [r['candidate_id'] for r in manifest['records']] == [r['candidate_id'] for r in plan['cases']],
        'Exact original66 order and final execution binding')
    for case, row in zip(plan['cases'], manifest['records']):
        geometry.need(all(row[k] == case[k] for k in ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id'))
            and row['reused_original_condition'] is (not case['E_extraction_required']), 'Own source/B/map provenance')
        if row['reused_original_condition']:
            geometry.need(row['condition'] == case['actual_motion_condition']['condition'], 'Original reused maps unchanged')
        geometry.load_condition(row)
    return manifest


def execute(plan_ref, output, *, root_reviewed_bounded_full_distribution_trial, root_authorized_source_sha):
    geometry.need(root_reviewed_bounded_full_distribution_trial is True,
        'Root must review the intact interface and accepted teachers and authorize a bounded full-distribution trial')
    geometry.need(root_authorized_source_sha == geometry.binding(__file__)['sha256'],
                  'Root separately reviewed/authorized exact extraction source required')
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
        'Root-only original GPU0/ResourceGuard environment')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive direct new E output')
    out.mkdir()
    report = dict(schema=TERMINAL, plan=plan_ref, completed=False, producer_pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), A_M_forwards=0, B_M_forwards=0,
        M_forwards=0, stitching_forwards=0, new_conditions=0, reused_conditions=0,
        SD2_UNet=0, VAE=0, appearance=0, warp=0, LP_RGB_generator=0, optimizer_created=False,
        training_updates=0, sampling=0, new_teacher_images=0, neural_models_loaded=[],
        authorization='Explicit root review for one bounded full-distribution learning trial; no pilot visual-success attestation',
        automatic_followup=False, test_or_val_used=False, quality_improvement_claimed=False,
        records=[dict(candidate_id=r['candidate_id'], status='unattempted') for r in plan['cases']])
    geometry.save_new(out/'execution_plan.json', report)
    started = time.monotonic()
    modules, handles, manifest_rows = {}, [], []
    before = None
    try:
        import numpy as np
        import torch
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        sys.path.insert(0, str(geometry.path_for('third_party/LivePortrait')))
        from src.modules.motion_extractor import MotionExtractor
        from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork
        from src.utils.camera import headpose_pred_to_degree, get_rotation_matrix

        guard = ResourceGuard(out/'resources')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        with guard.work('load_only_frozen_M_and_stitching', gpu_compute=False), torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261029)
            M = MotionExtractor(**plan['M_config'])
            S = StitchingRetargetingNetwork(**plan['stitching_config'])
            M.load_state_dict(torch.load(geometry.path_for(plan['motion_weights']['motion_extractor.pth']['path']),
                                        map_location='cpu', weights_only=True), strict=True)
            state = torch.load(geometry.path_for(plan['motion_weights']['stitching_retargeting_module.pth']['path']),
                               map_location='cpu', weights_only=True)['retarget_shoulder']
            S.load_state_dict({(n[7:] if n.startswith('module.') else n): v for n, v in state.items()}, strict=True)
            del state
            modules = {'M': M.eval().requires_grad_(False).cuda(), 'stitching': S.eval().requires_grad_(False).cuda()}
            before = geometry.frozen_sha(modules)
        report.update(neural_models_loaded=['M', 'stitching_only'], frozen_before=before)
        for label, module in modules.items():
            def count(mod, args, *, label=label):
                report['M_forwards' if label == 'M' else 'stitching_forwards'] += 1
            handles.append(module.register_forward_pre_hook(count))
        mask = torch.as_tensor(geometry.expression_mask(), device='cuda:0')

        def extract(crop, is_A):
            geometry.checked(crop['crop256'])
            with Image.open(geometry.path_for(crop['crop256']['path'])) as image:
                pixels = np.asarray(image).copy()
            geometry.need(pixels.shape == (256, 256, 3) and pixels.dtype == np.uint8, 'Exact bound RGB256 crop')
            x = torch.from_numpy(pixels[None].astype(np.float32)/255.).permute(0, 3, 1, 2).cuda()
            report['A_M_forwards' if is_A else 'B_M_forwards'] += 1
            raw = M(x)
            geometry.need(set(raw) == {'pitch', 'yaw', 'roll', 't', 'exp', 'scale', 'kp'}, 'Original M fields')
            result = {k: headpose_pred_to_degree(raw[k])[:, None] for k in ('pitch', 'yaw', 'roll')}
            result['rotation'] = get_rotation_matrix(result['pitch'], result['yaw'], result['roll'])
            result['translation_xy'] = raw['t'][:, :2].clone()
            if is_A:
                result['selected_expression45'] = raw['exp'].reshape(1, 21, 3)[:, mask].clone()
            else:
                result.update(canonical_kp=raw['kp'].reshape(1, 21, 3), expression=raw['exp'].reshape(1, 21, 3), scale=raw['scale'])
            geometry.need(all(v.dtype == torch.float32 and bool(v.isfinite().all()) for v in result.values()),
                          'Finite original FP32 motion fields')
            return result

        with np.load(geometry.path_for(plan['B01_template']['path']), allow_pickle=False) as payload:
            B01_arrays = {k: payload[k].copy() for k in payload.files}
        geometry.need(geometry.array_receipts(B01_arrays) == plan['B01_template_arrays'], 'Exact old B01 template bytes/arrays')
        with guard.work('extract_only_new_B00_motion_template'), torch.inference_mode():
            B00 = extract(plan['B_records']['B00']['B_crop'], False)
            kp_source = B00['scale'][..., None] * (B00['canonical_kp'] @ B00['rotation'] + B00['expression'])
            kp_source[:, :, :2] += B00['translation_xy'][:, None, :]
        B00_arrays = {'B_'+k: v.cpu().numpy().copy() for k, v in B00.items()}
        B00_arrays['B_kp_source'] = kp_source.cpu().numpy().copy()
        report['B_templates'] = dict(B00=geometry.save_arrays(out/'B00_template.npz', B00_arrays),
            B01=dict(file=plan['B01_template'], arrays=plan['B01_template_arrays'], reused_original=True))
        all_B_arrays = {'B00': B00_arrays, 'B01': B01_arrays}
        B_tensors = {bid: {k[2:]: torch.from_numpy(v).cuda() for k, v in arrays.items()}
                     for bid, arrays in all_B_arrays.items()}
        for case, row in zip(plan['cases'], report['records']):
            cid, b_id = case['candidate_id'], case['b_id']
            if not case['E_extraction_required']:
                original = case['actual_motion_condition']
                geometry.load_condition(original)
                manifest_rows.append(dict(original, group_id=case['group_id'], split='train',
                    reused_original_condition=True, readiness=plan['readiness']))
                row.update(status='reused', condition=original['condition'], receipt=original['receipt'])
                report['reused_conditions'] += 1
                continue
            row['status'] = 'attempted'
            arrays = {}
            receipt_path = out/(cid+'_receipt.json')
            try:
                B = B_tensors[b_id]
                arrays = dict(all_B_arrays[b_id])
                with guard.work('motion_condition_'+cid), torch.inference_mode():
                    A = extract(case['A_crop'], True)
                    used = B['expression'].clone()
                    used[:, mask] = A['selected_expression45']
                    translation = torch.cat((A['translation_xy'], torch.zeros((1, 1), device='cuda:0')), dim=1)
                    pre = B['scale'][..., None] * (B['canonical_kp'] @ A['rotation'] + used) + translation[:, None, :]
                    delta = S(torch.cat((B['kp_source'].reshape(1, -1), pre.reshape(1, -1)), dim=1))
                    geometry.need(delta.shape == (1, 65) and bool(delta.isfinite().all()), 'Finite original stitching63+xy')
                    post = pre.clone()
                    post += delta[:, :63].reshape(1, 21, 3)
                    post[:, :, :2] += delta[:, 63:].reshape(1, 1, 2)
                    arrays.update({'A_'+k: v.cpu().numpy().copy() for k, v in A.items()})
                    arrays.update(used_expression=used.cpu().numpy().copy(), A_translation_z_zero=translation.cpu().numpy().copy(),
                        pre_stitch_D=pre.cpu().numpy().copy(), stitching_delta=delta.cpu().numpy().copy(), post_stitch_D=post.cpu().numpy().copy())
                arrays['expression_coordinate_mask'] = geometry.expression_mask().astype(np.int8)
                arrays['B_M_o2c'] = np.asarray(case['B_crop']['M_o2c'], dtype=np.float64)
                arrays['B_M_c2o'] = np.asarray(case['B_crop']['M_c2o'], dtype=np.float64)
                crop_maps = geometry.crop_heatmaps(arrays['post_stitch_D'])
                full_maps = geometry.inverse_affine_heatmaps(crop_maps, arrays['B_M_o2c'])
                arrays.update(geometry.area_pyramid(full_maps))
                del crop_maps, full_maps
                condition = geometry.save_arrays(out/(cid+'_condition.npz'), arrays)
                maps = {str(size): dict(key='condition_B'+str(size),
                        **condition['arrays']['condition_B'+str(size)]) for size in (64, 32, 16, 8)}
                record = dict(candidate_id=cid, sample_id=case['sample_id'], group_id=case['group_id'], split='train',
                    b_id=b_id, condition=condition['file'], maps=maps, receipt=None,
                    reused_original_condition=False, Xprime_to_condition=False, A_kp_scale_appearance_exported=False)
                geometry.load_condition(record)
                row.update(status='completed', formal_condition=condition, input_binding=case,
                    B_template=report['B_templates'][b_id]['file'], Xprime_to_condition=False,
                    no_LP_RGB_rendering=True, coordinate_semantics=plan['coordinates'])
                report['new_conditions'] += 1
            except BaseException as error:
                row.update(status='failed', error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
                if arrays:
                    try: row['partial_arrays'] = geometry.save_arrays(out/(cid+'_partial.npz'), arrays, allow_nonfinite=True)
                    except BaseException as partial_error: row['partial_save_error'] = type(partial_error).__name__+': '+str(partial_error)
            finally:
                geometry.save_new(receipt_path, dict(plan=plan_ref, **row))
                row['receipt'] = geometry.binding(receipt_path)
            if row['status'] == 'completed':
                record['receipt'] = row['receipt']
                manifest_rows.append(record)
        after = geometry.frozen_sha(modules)
        geometry.need(after == before and all(not m.training and all(not p.requires_grad and p.grad is None
            for p in m.parameters()) for m in modules.values()), 'M/S frozen weights and gradNone exact')
        report.update(frozen_after=after, frozen_unchanged=True)
        geometry.need(report['A_M_forwards'] == 64 and report['B_M_forwards'] == 1
            and report['M_forwards'] == 65 and report['stitching_forwards'] == 64
            and report['new_conditions'] == 64 and report['reused_conditions'] == 2
            and len(manifest_rows) == 66 and all(r['status'] in ('completed', 'reused') for r in report['records']),
            'Exactly64 new/two reused,65M/64S and no failed replacements required')
        for ref in (plan['source'], plan['readiness'], plan['reference_plan'], plan['original_two_manifest'],
                    plan['original_two_terminal'], plan['B01_template'], *plan['code'].values(), *plan['motion_weights'].values()):
            geometry.checked(ref)
        report['source_weights_and_provenance_files_unchanged'] = True
        geometry.save_new(out/'manifest.json', dict(schema=MANIFEST, plan=plan_ref, source=plan['source'],
            readiness=plan['readiness'], records=manifest_rows, B_templates=report['B_templates'],
            B_records=plan['B_records'], coordinates=plan['coordinates'], planned_budget=BUDGET,
            new_conditions=64, reused_conditions=2, no_Xprime_to_condition=True, no_LP_RGB_rendering=True,
            final_execution_terminal_path=(out/'terminal_report.json').relative_to(ROOT).as_posix(),
            automatic_followup=False, test_or_val_used=False, training_authorized_by_this_manifest=False))
        report.update(completed=True, manifest=geometry.binding(out/'manifest.json'))
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in reversed(handles): handle.remove()
        if modules and before is not None:
            try:
                final = geometry.frozen_sha(modules)
                report.update(frozen_after=final, frozen_unchanged=final == before,
                    all_gradients_None=all(p.grad is None for m in modules.values() for p in m.parameters()))
                geometry.need(report['frozen_unchanged'] and report['all_gradients_None'], 'Final E frozen closure')
            except BaseException as error:
                report.update(completed=False, frozen_check_error=type(error).__name__+': '+str(error))
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
            completed_cases=sum(r['status'] == 'completed' for r in report['records']),
            failed_cases=sum(r['status'] == 'failed' for r in report['records']),
            unattempted_cases=sum(r['status'] == 'unattempted' for r in report['records']),
            diagnostic_hooks_removed=True)
        if not report['completed'] and manifest_rows:
            geometry.save_new(out/'partial_manifest_NOT_TRAINING_READY.json', dict(schema=MANIFEST,
                completed=False, training_ready=False, plan=plan_ref, records=manifest_rows, failures=report['records']))
        geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--root-reviewed-bounded-full-distribution-trial', action='store_true')
    parser.add_argument('--root-authorized-source-sha')
    args = parser.parse_args()
    geometry.need(not (args.execute and args.freeze_plan), 'Separate explicit metadata freeze and model execution')
    if args.execute:
        geometry.need(args.plan and args.plan_sha and args.out and args.root_authorized_source_sha,
                      'Frozen plan/output/source authorization required')
        report, ref = execute(dict(path=str(args.plan), sha256=args.plan_sha), args.out,
            root_reviewed_bounded_full_distribution_trial=args.root_reviewed_bounded_full_distribution_trial,
            root_authorized_source_sha=args.root_authorized_source_sha)
        print(json.dumps(dict(completed=report['completed'], terminal=ref,
            M_forwards=report['M_forwards'], stitching_forwards=report['stitching_forwards'],
            new_conditions=report['new_conditions'], reused_conditions=report['reused_conditions'])))
        return 0 if report['completed'] else 1
    result = dict(prepared_only=True, source=geometry.binding(__file__), readiness=READINESS,
        budget=BUDGET, models_loaded=False, torch_imported='torch' in sys.modules,
        automatic_execution=False, automatic_followup=False)
    if args.freeze_plan:
        plan = expected_plan()
        out = geometry.path_for(args.freeze_plan)
        geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive direct metadata plan output')
        out.mkdir()
        geometry.save_new(out/'plan.json', plan)
        result['plan'] = geometry.binding(out/'plan.json')
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
