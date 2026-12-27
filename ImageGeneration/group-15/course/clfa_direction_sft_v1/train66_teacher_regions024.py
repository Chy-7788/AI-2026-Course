"""Teacher-own mouth/eye spatial allocations; default never loads models.

Only an explicit root CPU execution reads the 66 bound TRAIN Xprime images.
One persistent official MP IMAGE detector measures each teacher's own mesh.
These are coarse spatial boxes, not visibility labels or anatomical masks.
No A/B ROI, LP implicit keypoints, teacher synthesis, Torch or G is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry

ROOT, NS = geometry.ROOT, geometry.NS
SCHEMA = 'train66_teacher_regions024_actual_manifest_v1'
TERMINAL = 'train66_teacher_regions024_actual_terminal_v1'
FORMAL = dict(path='outputs/course/clfa_direction_sft_v1/LP66_teacher_assembly001/formal_teacher_manifest.json',
    sha256='f42df222bb8f2312709250ffe76f522c45afa8dea3fbd9eba67d7202306cae86')
TASK = dict(path='weights/mediapipe/face_landmarker_float16_v1.task',
    sha256='64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff')
# Official mediapipe0.10.21 face_mesh_connections endpoint sets; execution
# also compares these constants with the installed official topology.
TOPOLOGY = dict(
    mouth=sorted((0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91,
        95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312,
        314, 317, 318, 321, 324, 375, 402, 405, 409, 415)),
    left_eye=sorted((263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398)),
    right_eye=sorted((33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173)))
POLICY = dict(schema='teacher_own_coarse_mouth_eye_boxes024_v1',
    mesh_input='Own bound Xprime RGB512; PIL EXTENT fullframe256 bilinear; normalized mesh xy in that full image',
    grid_size=64, region_names=list(TOPOLOGY), topology=TOPOLOGY,
    padding_each_side='max(0.25*axis_span, 2/64) in normalized full-image coordinates',
    raster='floor(lower*64):ceil(upper*64), upper exclusive; no point clamp; out-of-frame padded box excluded',
    minimum_horizontal_span=4./512., maximum_horizontal_span=.5, maximum_vertical_span=.4,
    maximum_single_region_fraction=.20, maximum_union_fraction=.35,
    invalid_region='baseline-only zero mask, keep source and explicit reason; never substitute A/B/LP points',
    visibility='Official MP has no trusted per-region visibility. Geometric localization is not proof of visibility.',
    explicit_exclusions='Optional root-reviewed teacher-SHA-bound region exclusion list; never automatic acceptance',
    latent_locality='Coarse VAE spatial allocation, not exact pixel-to-latent anatomical correspondence',
    coefficient=3., raw_inside_weight=4., raw_outside_weight=1.,
    normalization='mean(raw_weight*error.square())/mean(raw_weight)',
    same_weight_for_epsilon_and_anchor=True, A_B_ROI_used=False, LP21_used=False,
    semantic_visibility_proved=False, generalization_proved=False)


def formal_records():
    value = geometry.read(FORMAL)
    rows = value['records']
    geometry.need(value['frozen'] is True and value['formal_training_manifest'] is True
        and len(rows) == len({r['candidate_id'] for r in rows}) == 66
        and all(r['split'] == 'train' for r in rows), 'Exact accepted66 TRAIN teachers only')
    for row in rows:
        geometry.checked(row['teacher'])
    return rows


def exclusions_for(reference, rows):
    if reference is None:
        return {}
    value = geometry.read(reference)
    geometry.need(value['schema'] == 'train66_region_exclusions024_v1'
        and geometry.checked(value['formal_teacher_manifest']) == geometry.checked(FORMAL)
        and isinstance(value['records'], list), 'Explicit teacher-bound region exclusions required')
    known = {r['candidate_id']: r for r in rows}
    result = {}
    for item in value['records']:
        cid = item['candidate_id']
        geometry.need(cid in known and cid not in result and item['teacher_sha256'] == known[cid]['teacher']['sha256']
            and isinstance(item['regions'], dict) and set(item['regions']) <= set(TOPOLOGY)
            and all(isinstance(s, str) and s.strip() for s in item['regions'].values()), 'Unique own-teacher exclusions and reasons')
        result[cid] = dict(item['regions'])
    return result


def empty_regions(reason, exclusions=None):
    import numpy as np
    exclusions = exclusions or {}
    masks = {name: np.zeros((64, 64), dtype=np.uint8) for name in TOPOLOGY}
    metadata = {name: dict(status='baseline_only', reason=exclusions.get(name, reason),
        box64_xyxy=None, latent_pixels=0, semantic_visibility_proved=False) for name in TOPOLOGY}
    return masks, metadata


def regions_from_mesh(mesh, exclusions=None):
    """Pure CPU geometry; closed eyelids need no positive vertical opening."""
    import numpy as np
    exclusions = exclusions or {}
    mesh = np.asarray(mesh)
    geometry.need(mesh.dtype == np.float32 and mesh.ndim == 2 and mesh.shape[1] == 3
        and len(mesh) >= 468 and bool(np.isfinite(mesh).all()), 'Finite float32 official full mesh required')
    masks, metadata = empty_regions('not_attempted', exclusions)
    for name, indices in TOPOLOGY.items():
        if name in exclusions:
            continue
        xy = mesh[indices, :2].astype(np.float64)
        lo, hi = xy.min(0), xy.max(0)
        span = hi-lo
        reason = None
        if (xy < 0.).any() or (xy > 1.).any():
            reason = 'Own region landmarks outside full teacher frame; no coordinate clamp'
        elif not (POLICY['minimum_horizontal_span'] <= span[0] <= POLICY['maximum_horizontal_span']
                  and 0. <= span[1] <= POLICY['maximum_vertical_span']):
            reason = 'Degenerate or implausibly broad own-region geometry'
        padding = np.maximum(.25*span, 2./64.)
        lower, upper = lo-padding, hi+padding
        if reason is None and ((lower < 0.).any() or (upper > 1.).any()):
            reason = 'Padded own-region box leaves teacher frame; no clipped substitute'
        if reason is not None:
            metadata[name]['reason'] = reason
            continue
        x0, y0 = np.floor(lower*64).astype(int).tolist()
        x1, y1 = np.ceil(upper*64).astype(int).tolist()
        count = (x1-x0)*(y1-y0)
        if not (0 < count <= POLICY['maximum_single_region_fraction']*64*64):
            metadata[name]['reason'] = 'Invalid or excessive predeclared latent region area'
            continue
        masks[name][y0:y1, x0:x1] = 1
        metadata[name] = dict(status='spatial_localization_pass_visibility_unverified',
            reason='Own official mesh box passed fixed numeric spatial checks; not an occlusion label',
            box64_xyxy=[x0, y0, x1, y1], latent_pixels=count, semantic_visibility_proved=False)
    union = np.maximum.reduce(list(masks.values()))
    if int(union.sum()) > POLICY['maximum_union_fraction']*64*64:
        return empty_regions('Combined region area exceeds fixed bound; retain uniform baseline', exclusions)
    return masks, metadata


def mask_arrays(mesh, face_count, exclusions=None, failure_reason=None):
    import numpy as np
    if failure_reason is not None or face_count != 1:
        masks, metadata = empty_regions(failure_reason or 'Exactly one teacher face required', exclusions)
    else:
        masks, metadata = regions_from_mesh(mesh, exclusions)
    arrays = dict(landmarks_xyz=mesh, **masks)
    arrays['union'] = np.maximum.reduce(list(masks.values()))
    return arrays, metadata


def check_cpu():
    """No images, files, MP, Torch or model; check transform and fallback rules."""
    import numpy as np
    geometry.need('torch' not in sys.modules and 'mediapipe' not in sys.modules, 'No model framework needed')
    mesh = np.zeros((478, 3), dtype=np.float32)
    for name, indices in TOPOLOGY.items():
        center = {'mouth': (.5, .65), 'left_eye': (.65, .35), 'right_eye': (.35, .35)}[name]
        for j, index in enumerate(indices):
            mesh[index, :2] = [center[0]+(.05 if j % 2 else -.05), center[1]]
    arrays, meta = mask_arrays(mesh, 1)
    geometry.need(all(m['latent_pixels'] > 0 for m in meta.values()), 'Closed horizontal geometry remains localizable')
    geometry.need(np.array_equal(arrays['union'], np.maximum.reduce([arrays[k] for k in TOPOLOGY])), 'Exact non-stacking union')
    raw = 1.+3.*arrays['union'].astype(np.float32)
    geometry.need(float((raw/raw.mean()).mean()) > .999999
        and float((raw/raw.mean()).mean()) < 1.000001, 'Mean-one spatial allocation')
    excluded, info = mask_arrays(mesh, 1, {'mouth': 'Synthetic visibility exclusion'})
    geometry.need(not excluded['mouth'].any() and info['mouth']['status'] == 'baseline_only', 'Explicit exclusions preserved')
    invalid = mesh.copy(); invalid[TOPOLOGY['mouth'][0], 0] = -.1
    bad, _ = mask_arrays(invalid, 1)
    geometry.need(not bad['mouth'].any() and bad['left_eye'].any(), 'One bad region cannot borrow another source')
    missing, _ = mask_arrays(np.empty((0, 3), dtype=np.float32), 0)
    geometry.need(not missing['union'].any(), 'No face yields exact uniform baseline')
    multiple, _ = mask_arrays(mesh, 2)
    geometry.need(not multiple['union'].any(), 'Multiple faces yield exact uniform baseline')
    geometry.need('torch' not in sys.modules and 'mediapipe' not in sys.modules, 'Checks must stay model-free')
    return dict(passed=True, models_loaded=False, torch_imported=False, mediapipe_imported=False,
        actual_teacher_reads=0, new_images=0, actual_updates=0,
        checked=['own-fullframe-grid', 'closed-eye-span', 'mean-one-weight', 'union-no-stacking', 'explicit-exclusion', 'out-of-bounds', 'zero-face', 'multiple-face'])


def validate_manifest(manifest_ref, terminal_ref):
    """Rebuild every saved allocation from teacher-bound saved mesh, CPU only."""
    import numpy as np
    value, terminal = geometry.read(manifest_ref), geometry.read(terminal_ref)
    geometry.need(value['schema'] == SCHEMA and terminal['schema'] == TERMINAL
        and value['completed'] is terminal['completed'] is True and value['policy'] == POLICY
        and value['source'] == terminal['source'] == geometry.binding(__file__)
        and geometry.checked(terminal['manifest']) == geometry.checked(manifest_ref)
        and value['formal_teacher_manifest'] == FORMAL
        and terminal['attempted'] == terminal['completed_records'] == 66
        and terminal['models_closed'] is True and terminal['CPU_only'] is True
        and terminal['training_updates'] == terminal['new_teacher_images'] == terminal['G_calls'] == 0,
        'Genuine completed66 CPU024 extraction and exact source/policy required')
    geometry.checked(value['task']); geometry.need(value['task'] == TASK, 'Pinned official MP task')
    rows = formal_records()
    exclusions = exclusions_for(value['exclusions'], rows)
    expected = {r['candidate_id']: r for r in rows}
    geometry.need(len(value['records']) == len({r['candidate_id'] for r in value['records']}) == 66
        and {r['candidate_id'] for r in value['records']} == set(expected), 'No dropped or duplicate TRAIN record')
    for row in value['records']:
        cid = row['candidate_id']
        geometry.need(row['teacher'] == expected[cid]['teacher'] and row['split'] == 'train'
            and row['exclusions'] == exclusions.get(cid, {}), 'Actual own-teacher bytes/region exclusions required')
        with np.load(geometry.path_for(geometry.checked(row['arrays'])['path']), allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in saved.files}
        geometry.need(set(arrays) == set(TOPOLOGY) | {'union', 'landmarks_xyz'}
            and geometry.array_receipts(arrays) == row['array_receipts'], 'Exact saved mesh/mask array bytes')
        replay, metadata = mask_arrays(arrays['landmarks_xyz'], row['face_count'], row['exclusions'], row['failure_reason'])
        geometry.need(metadata == row['regions'] and all(np.array_equal(arrays[k], v) for k, v in replay.items()),
            'Each actual region must reproduce from its own saved mesh and fixed rule')
        count = int(arrays['union'].sum())
        geometry.need(row['union_pixels'] == count and row['status'] == ('weighted' if count else 'baseline_only')
            and row['raw_weight_mean'] == 1.+3.*count/4096., 'Exact mean-normalized per-teacher allocation receipt')
        geometry.checked(row['overlay'])
    return value


def execute(output, *, root_authorized_source_sha, exclusions_ref=None):
    geometry.need(root_authorized_source_sha == geometry.binding(__file__)['sha256'], 'Root-reviewed exact024 source')
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 'torch' not in sys.modules,
        'Explicit CPU-only process with CUDA_VISIBLE_DEVICES empty; no Torch')
    geometry.need(importlib.metadata.version('mediapipe') == '0.10.21', 'Pinned mediapipe0.10.21')
    rows = formal_records(); exclusions = exclusions_for(exclusions_ref, rows)
    geometry.checked(TASK)
    out = geometry.path_for(output)
    geometry.need(out.parent == NS.resolve() and not out.exists(), 'Exclusive new024 direct output; never replace artifacts')
    out.mkdir()
    source = geometry.binding(__file__)
    report = dict(schema=TERMINAL, source=source, completed=False, CPU_only=True, attempted=0, completed_records=0,
        weighted_records=0, baseline_only_records=0, actual_detector_calls=0, G_calls=0, training_updates=0,
        new_teacher_images=0, models_closed=False, started_utc=datetime.now(timezone.utc).isoformat())
    geometry.save_new(out/'execution_plan.json', dict(source=source, formal_teacher_manifest=FORMAL,
        task=TASK, exclusions=exclusions_ref, policy=POLICY, CPU_only=True, requested_records=66, automatic_followup=False))
    records = []; started = time.monotonic()
    try:
        import numpy as np
        from PIL import Image, ImageDraw
        import mediapipe as mp
        from mediapipe.python.solutions import face_mesh_connections as connections
        official = dict(mouth=connections.FACEMESH_LIPS, left_eye=connections.FACEMESH_LEFT_EYE,
                        right_eye=connections.FACEMESH_RIGHT_EYE)
        geometry.need({k: sorted({i for pair in pairs for i in pair}) for k, pairs in official.items()} == TOPOLOGY,
            'Installed official topology must equal predeclared endpoint sets')
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(geometry.path_for(TASK['path'])),
                delegate=mp.tasks.BaseOptions.Delegate.CPU), running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=2, min_face_detection_confidence=.5, min_face_presence_confidence=.5,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False)
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            for original in rows:
                cid = original['candidate_id']; teacher = original['teacher']
                geometry.checked(teacher)
                folder = out/cid; folder.mkdir()
                with Image.open(geometry.path_for(teacher['path'])) as image:
                    geometry.need(image.mode == 'RGB' and image.size == (512, 512), 'Actual final Xprime RGB512')
                    full = image.copy()
                    small = image.transform((256, 256), Image.Transform.EXTENT, (0., 0., 512., 512.),
                        resample=Image.Resampling.BILINEAR)
                mesh = np.empty((0, 3), dtype=np.float32)
                failure, count = None, 0
                report['attempted'] += 1
                try:
                    report['actual_detector_calls'] += 1
                    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(small).copy()))
                    count = len(found.face_landmarks)
                    if count == 1:
                        mesh = np.asarray([[p.x, p.y, p.z] for p in found.face_landmarks[0]], dtype=np.float32)
                        geometry.need(mesh.ndim == 2 and mesh.shape[1] == 3 and len(mesh) >= 468
                            and bool(np.isfinite(mesh).all()), 'Official own mesh must be finite and complete')
                    else:
                        failure = 'Exactly one own-teacher face required; observed '+str(count)
                except Exception as error:
                    failure = type(error).__name__+': '+str(error)
                    mesh = np.empty((0, 3), dtype=np.float32)
                arrays, regions = mask_arrays(mesh, count, exclusions.get(cid), failure)
                np.savez_compressed(folder/'regions.npz', **arrays)
                draw = ImageDraw.Draw(full)
                for name, color in (('mouth', 'red'), ('left_eye', 'lime'), ('right_eye', 'cyan')):
                    box = regions[name]['box64_xyxy']
                    if box is not None:
                        x0, y0, x1, y1 = [8*x for x in box]
                        draw.rectangle((x0, y0, x1-1, y1-1), outline=color, width=2)
                draw.text((4, 4), cid+'  CPU MASK OVERLAY; original Xprime unchanged', fill='yellow', stroke_width=1, stroke_fill='black')
                full.save(folder/'mask_overlay.png')
                union_pixels = int(arrays['union'].sum())
                row = dict(candidate_id=cid, sample_id=original['sample_id'], split='train', teacher=teacher,
                    teacher_receipt=original['candidate_receipt'], face_count=count, failure_reason=failure,
                    exclusions=exclusions.get(cid, {}), regions=regions, arrays=geometry.binding(folder/'regions.npz'),
                    array_receipts=geometry.array_receipts(arrays), overlay=geometry.binding(folder/'mask_overlay.png'),
                    union_pixels=union_pixels, raw_weight_mean=1.+3.*union_pixels/4096.,
                    status='weighted' if union_pixels else 'baseline_only', semantic_visibility_proved=False)
                geometry.save_new(folder/'record.json', row); records.append(row)
                report['completed_records'] += 1
                report['weighted_records' if union_pixels else 'baseline_only_records'] += 1
                geometry.checked(teacher)
                print(json.dumps(dict(candidate_id=cid, status=row['status'], union_pixels=union_pixels)), flush=True)
        report['models_closed'] = True
        geometry.need(len(records) == report['attempted'] == report['completed_records'] == 66
            and 'torch' not in sys.modules, 'All66 slots retained and model-free Torch/G closure')
        geometry.checked(FORMAL); geometry.checked(TASK); geometry.checked(source)
        if exclusions_ref is not None: geometry.checked(exclusions_ref)
        manifest = dict(schema=SCHEMA, completed=True, source=source, formal_teacher_manifest=FORMAL,
            task=TASK, mediapipe_version='0.10.21', CPU_only=True, policy=POLICY, exclusions=exclusions_ref,
            records=records, status_counts=dict(Counter(r['status'] for r in records)),
            training_updates=0, new_teacher_images=0, automatic_followup=False, quality_improvement_claimed=False)
        geometry.save_new(out/'manifest.json', manifest)
        report.update(completed=True, manifest=geometry.binding(out/'manifest.json'), torch_imported=False)
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
    geometry.save_new(out/'terminal_report.json', report)
    return report, geometry.binding(out/'terminal_report.json')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--root-authorized-source-sha')
    parser.add_argument('--exclusions', type=Path); parser.add_argument('--exclusions-sha')
    parser.add_argument('--check-cpu', action='store_true')
    args = parser.parse_args()
    geometry.need(not (args.execute and args.check_cpu), 'Checks and real teacher extraction are separate')
    if args.execute:
        geometry.need(args.out and args.root_authorized_source_sha, 'Exclusive output and exact root source authorization')
        geometry.need(bool(args.exclusions) == bool(args.exclusions_sha), 'Both exclusions path/hash or neither')
        reference = dict(path=str(args.exclusions), sha256=args.exclusions_sha) if args.exclusions else None
        report, ref = execute(args.out, root_authorized_source_sha=args.root_authorized_source_sha, exclusions_ref=reference)
        print(json.dumps(dict(completed=report['completed'], terminal=ref, attempted=report['attempted'])))
        return 0 if report['completed'] else 1
    result = dict(prepared_only=True, source=geometry.binding(__file__), policy=POLICY,
        formal_teacher_manifest=FORMAL, task=TASK, teacher_files_read=False, models_loaded=False,
        torch_imported='torch' in sys.modules, mediapipe_imported='mediapipe' in sys.modules,
        automatic_training=False, automatic_followup=False)
    if args.check_cpu: result['checks'] = check_cpu()
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
