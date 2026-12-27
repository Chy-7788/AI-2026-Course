"""CPU preparation of cached LP motion deltas for the new G-owned FiLM route.

Only the existing019 TRAIN66 NPZ point arrays are read.  No VAL payload, image,
teacher latent, torch tensor, neural model or E extraction is used.  This new
LP21xyz representation is deliberately incompatible with the historical E63.
Nothing is executed on import; root reviews source before any CLI invocation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

from ..lp_spatial_condition006 import prepare as geometry

ROOT = geometry.ROOT
NS = geometry.NS
SCHEMA = 'motion_delta_film031_prepare_plan_v1'
MANIFEST = 'motion_delta_film031_actual_manifest_v1'
TERMINAL = 'motion_delta_film031_prepare_terminal_v1'
REPRESENTATION = 'LP21xyz_post_stitch_minus_own_B_source_v1'
TRAIN_MANIFEST = dict(path='outputs/course/clfa_direction_sft_v1/LP66_train66_spatial_extract019_run001/manifest.json',
    sha256='6c2712d0adc75446839309b95c05f5d84ba600cfece92b4cced2b42cc3685389')
TRAIN_TERMINAL = dict(path='outputs/course/clfa_direction_sft_v1/LP66_train66_spatial_extract019_run001/terminal_report.json',
    sha256='14b4fcae19a1d19562f6b7190a4106c8d1914b0219c1491673e73e7f9e027c59')
COMPARISON025 = dict(path='outputs/course/clfa_direction_sft_v1/LP66_region_sft025_plan001/plan.json',
    sha256='693315a0933d0004a495d31ea4fe92ffd57a39daff8fba6729cf385e2ce29aa7')
TRAINING_PLAN = COMPARISON025
GEOMETRY_SHA = '7bb93ca4c73ba38946641e5c6b31df7534f83736a8c801ab4fcd84f4bc3d0b1a'
POLICY = dict(representation_schema=REPRESENTATION, source='B_kp_source', drive='post_stitch_D',
    raw='float32(drive-source), then reshape(1,63) in C-order point-major xyz',
    fit_split='train', fit_count=66, fit_dtype='float64 from the already computed float32 delta',
    ddof=0, mean='per-coordinate TRAIN66 mean', std='per-coordinate TRAIN66 population std',
    minimum_scale='0.1 * median(all63 TRAIN population standard deviations)',
    scale='maximum(std,minimum_scale)', normalize='float64((raw_delta-mean)/scale), then cast float32',
    clip=False, val_fit=False, test_fit=False, zero_standardized_means='TRAIN mean motion, not neutral',
    optical_calibration_proved=False, identity_independence_proved=False,
    legacy_E63_compatible=False, old_checkpoint_compatible=False)
BUDGET = dict(original_condition_files=66, train_conditions=66, val_conditions=0,
    normalization_files=1, new_condition_files=66, neural_models=0, E_forwards=0,
    UNet_forwards=0, VAE_encodes=0, VAE_decodes=0, images=0, new_teachers=0,
    backwards=0, optimizer_updates=0, scores=0, torch_imports=0)
need = geometry.need


def _checked_inputs():
    """Read only fixed JSON provenance; do not invoke the E producer modules."""
    need(geometry.binding(geometry.__file__)['sha256'] == GEOMETRY_SHA, 'Unchanged pure geometry helpers required')
    train = geometry.read(TRAIN_MANIFEST)
    train_end = geometry.read(TRAIN_TERMINAL)
    comparison = geometry.read(COMPARISON025)
    need(train['schema'] == 'train66_spatial_extract019_actual_manifest_v1'
        and train_end['schema'] == 'train66_spatial_extract019_terminal_v1'
        and train_end['completed'] is True and train_end['frozen_unchanged'] is True
        and train_end['all_gradients_None'] is True and train_end['failed_cases'] == 0
        and train_end['unattempted_cases'] == 0 and geometry.checked(train_end['manifest']) == TRAIN_MANIFEST
        and train_end['plan'] == train['plan'] and len(train['records']) == 66,
        'Actual completed frozen019 E provenance with no failed/replaced cache')
    need(train_end['M_forwards'] == 65 and train_end['stitching_forwards'] == 64
        and train_end['new_conditions'] == 64 and train_end['reused_conditions'] == 2,
        'Preserve actual extraction counts, no new E')
    need(comparison['schema'] == 'train66_region_sft025_plan_v1' and comparison['frozen'] is True
        and geometry.checked(comparison['E_manifest']) == TRAIN_MANIFEST
        and geometry.checked(comparison['E_terminal']) == TRAIN_TERMINAL
        and len(comparison['records']) == 66 and len(comparison['schedule']) == 1056
        and comparison['budget']['AdamW_updates'] == 528, 'Same025 full-distribution comparison')
    own_fields = ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id')
    need(all(all(a[k] == b[k] for k in own_fields) for a, b in zip(train['records'], comparison['records'])),
        'TRAIN019 order/source/own B must match025 exactly')
    need(len({r['candidate_id'] for r in train['records']}) == 66
        and len({r['sample_id'] for r in train['records']}) == 66
        and len({r['group_id'] for r in train['records']}) == 66
        and all(r['split'] == 'train' for r in train['records'])
        and Counter(r['b_id'] for r in train['records']) == {'B00': 35, 'B01': 31}, 'Fixed distinct TRAIN66')
    return train


def _read_points(ref):
    """Lazy NPZ access: hashes the file but materializes only the two point arrays."""
    import numpy as np
    geometry.checked(ref)
    with np.load(geometry.path_for(ref['path']), allow_pickle=False) as stored:
        arrays = {k: stored[k].copy() for k in ('B_kp_source', 'post_stitch_D')}
    need(all(a.shape == (1, 21, 3) and a.dtype == np.float32 and bool(np.isfinite(a).all())
        for a in arrays.values()), 'Finite original float32 LP21xyz points required')
    arrays['raw_delta'] = np.ascontiguousarray((arrays['post_stitch_D'] - arrays['B_kp_source']).reshape(1, 63))
    need(bool(np.isfinite(arrays['raw_delta']).all()), 'Finite point-major xyz subtraction required')
    return arrays


def _fit_train(train_arrays):
    import numpy as np
    need(len(train_arrays) == 66, 'Fit exactly66 TRAIN rows, never VAL')
    matrix = np.concatenate([row['raw_delta'] for row in train_arrays], axis=0).astype(np.float64)
    mean = matrix.mean(axis=0, keepdims=True, dtype=np.float64)
    std = matrix.std(axis=0, keepdims=True, ddof=0, dtype=np.float64)
    floor = np.asarray([.1 * np.median(std)], dtype=np.float64)
    need(bool(np.isfinite(floor).all()) and float(floor[0]) > 0., 'Positive TRAIN-derived scale floor required')
    return dict(mean=mean, std=std, scale=np.maximum(std, floor[0]), floor=floor)


def normalize_delta(raw_delta, normalization):
    """New inference must use this same float64 computation before the FP32 G input."""
    import numpy as np
    need(raw_delta.shape == (1, 63) and raw_delta.dtype == np.float32
        and bool(np.isfinite(raw_delta).all()), 'Only raw finite float32[1,63] LP motion delta')
    value = (raw_delta.astype(np.float64) - normalization['mean']) / normalization['scale']
    result = np.ascontiguousarray(value.astype(np.float32))
    need(bool(np.isfinite(result).all()), 'Standardization must remain finite, with no clipping')
    return result


def _range(value):
    import numpy as np
    return dict(min=float(value.min()), max=float(value.max()), max_abs=float(np.abs(value).max()))


def _inspect():
    """Fit and derive TRAIN only; VAL preparation is a separate later operation."""
    import numpy as np
    train = _checked_inputs()
    train_arrays = [_read_points(r['condition']) for r in train['records']]
    normalization = _fit_train(train_arrays)
    arrays = train_arrays
    rows = []; templates = {}
    for source, values in zip(train['records'], arrays):
        own_B = geometry.array_sha(values['B_kp_source'])
        need(templates.setdefault(source['b_id'], own_B) == own_B, 'Own B source template must agree across every condition')
        values['delta_standardized'] = normalize_delta(values['raw_delta'], normalization)
        row = {k: source.get(k) for k in ('candidate_id', 'sample_id', 'group_id', 'split', 'b_id')}
        row.update(source_condition=geometry.checked(source['condition']), source_receipt=geometry.checked(source['receipt']),
            representation_schema=REPRESENTATION, arrays=geometry.array_receipts(values),
            raw_range=_range(values['raw_delta']), standardized_range=_range(values['delta_standardized']),
            standardized_coordinates_above_abs6=int((np.abs(values['delta_standardized']) > 6.).sum()),
            clipped=False, teacher='unchanged025 target; not opened here',
            teacher_fit_metrics='NA', Xprime_to_condition=False, A_RGB_to_G=False)
        rows.append(row)
    need(len({r['arrays']['raw_delta']['sha256'] for r in rows}) == 66, 'Retain66 distinct actual TRAIN motions')
    stats = dict(arrays=geometry.array_receipts(normalization), floor=float(normalization['floor'][0]),
        mean_range=_range(normalization['mean']), std_range=_range(normalization['std']),
        std_median=float(np.median(normalization['std'])),
        dimensions_floored=int((normalization['std'] < normalization['floor'][0]).sum()),
        fitted_source_ids=[r['candidate_id'] for r in rows], fitted_manifest=TRAIN_MANIFEST,
        fit_count=66, fit_split='train', val_used_for_fit=False)
    return rows, arrays, normalization, stats, templates


def expected_plan():
    rows, _, _, stats, templates = _inspect()
    return dict(schema=SCHEMA, frozen=True, source=geometry.binding(__file__),
        geometry_source=geometry.binding(geometry.__file__), representation_schema=REPRESENTATION,
        policy=POLICY, normalization=stats, original_train_manifest=TRAIN_MANIFEST,
        original_train_terminal=TRAIN_TERMINAL, comparison025_plan=COMPARISON025,
        B_source_array_hashes=templates, records=rows, train_count=66, val_count=0,
        train_order=[r['candidate_id'] for r in rows],
        budget=BUDGET, test64_payloads_read=False, test_or_val_used=False,
        val_arrays_read=False, torch_imported=False,
        models_loaded=False, images_read=False, quality_improvement_claimed=False,
        automatic_followup=False, automatic_training=False, failed_or_partial_is_not_complete=True)


def validate_plan(reference):
    plan = geometry.read(reference)
    need(plan == expected_plan(), 'Frozen031 source/input point bytes/TRAIN-only statistics changed')
    return plan


def _save_arrays(path, arrays):
    import numpy as np
    receipts = geometry.array_receipts(arrays)
    with geometry.path_for(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(file=geometry.binding(path), arrays=receipts)


def load_normalization(reference):
    import numpy as np
    geometry.checked(reference)
    with np.load(geometry.path_for(reference['path']), allow_pickle=False) as stored:
        need(set(stored.files) == {'mean', 'std', 'scale', 'floor'}, 'Exactly four normalization arrays')
        arrays = {k: stored[k].copy() for k in stored.files}
    need(all(a.dtype == np.float64 and bool(np.isfinite(a).all())
        and a.shape == ((1,) if k == 'floor' else (1, 63)) for k, a in arrays.items()),
        'Only finite float64 normalization buffers; G still receives FP32[1,63]')
    floor = arrays['floor'][0]
    need(float(floor) > 0. and bool((arrays['std'] >= 0.).all())
        and floor == .1 * np.median(arrays['std'])
        and np.array_equal(arrays['scale'], np.maximum(arrays['std'], floor)),
        'Immutable TRAIN-derived population std with predeclared minimum scale')
    return arrays


def load_condition(row, normalization_ref=None):
    """After validate_manifest, return only detached-ready numpy FP32[1,63]."""
    import numpy as np
    need(row['representation_schema'] == REPRESENTATION and row['split'] in ('train', 'val')
        and row['clipped'] is False, 'New motion schema; historical E63 is not accepted')
    ref = geometry.checked(row['normalization'])
    if normalization_ref is not None:
        need(ref == geometry.checked(normalization_ref), 'Every row must use the same bound TRAIN normalization')
    normalization = load_normalization(ref)
    need(geometry.array_receipts(normalization) == row['normalization_arrays'], 'Bound normalization array bytes changed')
    expected = _read_points(row['source_condition'])
    expected['delta_standardized'] = normalize_delta(expected['raw_delta'], normalization)
    geometry.checked(row['condition'])
    with np.load(geometry.path_for(row['condition']['path']), allow_pickle=False) as stored:
        need(set(stored.files) == set(expected), 'Only source/drive/raw/standardized point arrays may be stored')
        actual = {k: stored[k].copy() for k in stored.files}
    need(geometry.array_receipts(actual) == row['arrays'] == geometry.array_receipts(expected)
        and all(np.array_equal(actual[k], expected[k]) for k in actual),
        'Raw/source/drive/standardized cache must exactly reproduce bound originals')
    value = actual['delta_standardized']
    need(value.shape == (1, 63) and value.dtype == np.float32 and bool(np.isfinite(value).all()),
        'New G input must be finite float32[1,63]')
    return value


def execute(plan_ref, output, *, root_authorized_source_sha):
    need(root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root-reviewed exact031 source required')
    need('torch' not in sys.modules, '031 preparation must use a clean CPU process with no torch imports')
    plan = validate_plan(plan_ref)
    out = geometry.path_for(output)
    need(out.parent == NS.resolve() and not out.exists(), 'Exclusive direct new output; no restart or overwrite')
    out.mkdir()
    report = dict(schema=TERMINAL, plan=geometry.checked(plan_ref), completed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), budget=BUDGET,
        train_conditions=0, val_conditions=0, normalization_written=False,
        torch_imported=False, models_loaded=False, E_forwards=0, UNet_forwards=0,
        VAE_encodes=0, VAE_decodes=0, images_read=0, training_updates=0, automatic_followup=False)
    try:
        rows, arrays, normalization, stats, templates = _inspect()
        need(rows == plan['records'] and stats == plan['normalization']
            and templates == plan['B_source_array_hashes'], 'CPU point preparation changed after freeze')
        saved = _save_arrays(out/'normalization.npz', normalization)
        need(saved['arrays'] == stats['arrays'], 'Written normalization arrays differ')
        normalization_ref = saved['file']; report['normalization_written'] = True
        actual_rows = []
        for row, values in zip(rows, arrays):
            saved = _save_arrays(out/(row['candidate_id']+'_motion_delta.npz'), values)
            need(saved['arrays'] == row['arrays'], 'Written point cache differs')
            actual = dict(row, condition=saved['file'], normalization=normalization_ref,
                normalization_arrays=stats['arrays'])
            load_condition(actual, normalization_ref)
            actual_rows.append(actual)
            report['train_conditions' if row['split'] == 'train' else 'val_conditions'] += 1
        need(report['train_conditions'] == 66 and report['val_conditions'] == 0
            and 'torch' not in sys.modules, 'Exactly66 TRAIN CPU point caches, no VAL/torch/models')
        manifest = dict(schema=MANIFEST, source=geometry.binding(__file__), plan=geometry.checked(plan_ref),
            representation_schema=REPRESENTATION, policy=POLICY, normalization=normalization_ref,
            normalization_arrays=stats['arrays'], normalization_statistics=stats,
            original_train_manifest=TRAIN_MANIFEST,
            comparison025_plan=COMPARISON025, records=actual_rows,
            train_records=actual_rows,
            final_execution_terminal_path=str(out/'terminal_report.json'),
            val_used_for_fit=False, test_or_val_used=False, val_arrays_read=False,
            test64_payloads_read=False, automatic_followup=False,
            quality_improvement_claimed=False, legacy_E63_compatible=False)
        geometry.save_new(out/'manifest.json', manifest)
        report.update(completed=True, manifest=geometry.binding(out/'manifest.json'),
            torch_imported='torch' in sys.modules, finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error), traceback=traceback.format_exc(),
            finished_utc=datetime.now(timezone.utc).isoformat())
        raise
    finally:
        geometry.save_new(out/'terminal_report.json', report)
    return report


def validate_manifest(manifest_ref, terminal_ref):
    manifest = geometry.read(manifest_ref); terminal = geometry.read(terminal_ref)
    need(manifest['schema'] == MANIFEST and terminal['schema'] == TERMINAL
        and terminal['completed'] is True and terminal['train_conditions'] == 66
        and terminal['val_conditions'] == 0 and terminal['normalization_written'] is True
        and terminal['torch_imported'] is False and terminal['models_loaded'] is False
        and not any(k in terminal for k in ('error', 'traceback'))
        and geometry.checked(terminal['manifest']) == geometry.checked(manifest_ref)
        and geometry.path_for(manifest['final_execution_terminal_path']) == geometry.path_for(terminal_ref['path'])
        and terminal['plan'] == manifest['plan'], 'Only genuine completed CPU031 preparation')
    plan = validate_plan(manifest['plan'])
    need(manifest['source'] == plan['source'] and manifest['policy'] == plan['policy']
        and manifest['representation_schema'] == REPRESENTATION
        and manifest['normalization_statistics'] == plan['normalization']
        and manifest['original_train_manifest'] == TRAIN_MANIFEST
        and manifest['comparison025_plan'] == COMPARISON025
        and manifest['val_used_for_fit'] is False and manifest['test_or_val_used'] is False
        and manifest['val_arrays_read'] is False and manifest['legacy_E63_compatible'] is False
        and len(manifest['records']) == 66 and manifest['train_records'] == manifest['records'],
        'Fixed original provenance and TRAIN-only fitting/reading')
    normalization = load_normalization(manifest['normalization'])
    need(geometry.array_receipts(normalization) == manifest['normalization_arrays'] == plan['normalization']['arrays'],
        'Actual normalization must match frozen TRAIN-only statistics')
    for original, row in zip(plan['records'], manifest['records']):
        need({k: v for k, v in row.items() if k not in ('condition', 'normalization', 'normalization_arrays')} == original,
            'No dropped, replaced or rebound point record')
        load_condition(row, manifest['normalization'])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze-train', dest='freeze', action='store_true')
    mode.add_argument('--execute-train', dest='execute', action='store_true')
    parser.add_argument('--out'); parser.add_argument('--plan'); parser.add_argument('--plan-sha')
    parser.add_argument('--root-authorized-source-sha')
    args = parser.parse_args()
    need('torch' not in sys.modules, 'Clean CPU process only')
    if args.execute:
        need(all((args.out, args.plan, args.plan_sha, args.root_authorized_source_sha)), 'Explicit frozen plan/output/source SHA')
        result = execute(dict(path=args.plan, sha256=args.plan_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha)
    elif args.freeze:
        need(args.out and args.root_authorized_source_sha == geometry.binding(__file__)['sha256'],
            'Root-reviewed exact031 source and exclusive plan directory')
        out = geometry.path_for(args.out)
        need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new direct plan output')
        plan = expected_plan(); out.mkdir()
        geometry.save_new(out/'plan.json', plan)
        result = dict(prepared_only=True, plan=geometry.binding(out/'plan.json'),
            torch_imported=False, models_loaded=False, train_count=66, val_count=0, automatic_followup=False)
    else:
        need(args.out is None and args.plan is None and args.plan_sha is None, 'Default is read-only readiness, never writes')
        plan = expected_plan()
        result = dict(prepared_only=True, source=plan['source'], budget=BUDGET,
            normalization=plan['normalization'], torch_imported=False, models_loaded=False,
            images_read=False, automatic_followup=False, no_output_written=True)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
