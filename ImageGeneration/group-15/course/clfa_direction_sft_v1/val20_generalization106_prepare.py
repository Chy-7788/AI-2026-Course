"""NEW106: fixed remaining20 development-VAL metadata and own-A CPU crops.

Default reads only this source, imports no Torch and writes nothing. Metadata
freeze and official ONNX CPU cropping are separate explicit root invocations.
This module implements no E extraction, G sampling, scoring or training. The
twenty sources are historically exposed development data, never blind/test64.
Original087/096/097 are unchanged; no monkeypatch of their IDs or functions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
import traceback

from .lp_spatial_condition006 import prepare as geometry
from .motion_delta_film031 import prepare as motion031

ROOT, NS = geometry.ROOT, geometry.NS
SELECTION = dict(path='tmp/generalization_execution106/remaining20_selection002.json',
    sha256='2d26f45a6e15ce73fac09ee0a5e1a8887c70e0f1bc80e28f54b8a9cb16a6eb64')
RANKS = tuple(range(11, 24)) + tuple(range(25, 32))
IDS = tuple('LPXVAL32_%03d' % rank for rank in RANKS)
TRAIN031 = dict(path='outputs/course/clfa_direction_sft_v1/LP66_delta_film031_run001/manifest.json',
    sha256='8b3b50461d80c509f233eaaf35bde10ab1add7d524ed65aa0d2e110393521210')
# Same immutable original031 pins as087; no normalization fit in106.
TRAIN031_END = dict(path='outputs/course/clfa_direction_sft_v1/LP66_delta_film031_run001/terminal_report.json',
    sha256='ad0e515bbf7c9c595baf562afa0107634351d6deedfe435de1c39e0b6e13a0bc')
NORM = dict(path='outputs/course/clfa_direction_sft_v1/LP66_delta_film031_run001/normalization.npz',
    sha256='bf80282e3cfe525fb11dbeff3bdc54a53b4306b89116200c130278efb089e167')
GEOMETRY_SHA = '7bb93ca4c73ba38946641e5c6b31df7534f83736a8c801ab4fcd84f4bc3d0b1a'
MOTION031_SHA = 'f9eeaa1af7db0dace1bff913d88fd07b6890eec2961300cc62ea6c13edba573f'
METADATA011_SHA = 'd29ccc46a5f48a3e1cda904b0ebb9257bd1a19ec69be3e98e7d3dcb8c51019fc'
CPU_SOURCE_SNAPSHOT = dict(path='tmp/104_prepared/actual104_dependency_readonly_snapshot001.json',
    sha256='aa75ac8903bae29f927b2e043a48237b824752a2e3155f9090a1971fb2b31bd1')
META_SCHEMA = 'val20_generalization106_metadata_plan_v1'
CROP_SCHEMA = 'val20_generalization106_actual_CPU_crop_v1'
CROP_MANIFEST = 'val20_generalization106_CPU_crop_manifest_v1'
FORBIDDEN_MODULES = ('src.live_portrait_wrapper', 'src.modules.appearance_feature_extractor',
    'src.modules.warping_network', 'src.modules.spade_generator')
BUDGET = dict(selected_A=20, CPU_own_crop_attempts=20, new_E_forwards=0,
    M_forwards=0, stitching_forwards=0, new_conditions=0, G_sampling=0,
    SD2_UNet=0, VAE=0, LP_RGB_generator=0, teacher_images=0,
    normalization_fit_rows=0, training_updates=0, test64_payloads=0)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _authorize(digest):
    geometry.need(digest == geometry.binding(__file__)['sha256'], 'Exact root-reviewed106 source required')


def _exclusive(output):
    out = geometry.path_for(output)
    geometry.need(out.parent == NS.resolve() and not out.exists(),
        'Exclusive new direct106 output only; no restart, overwrite, append or retry')
    out.mkdir()
    return out


def _walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk(child)


def _check_refs(value):
    for row in _walk(value):
        if isinstance(row.get('path'), str) and isinstance(row.get('sha256'), str):
            geometry.checked(row)


def _check_crop_model_directory():
    # Official FaceAnalysis scans this whole directory, not just our two refs.
    folder = geometry.path_for('weights/motion_teacher/insightface/models/buffalo_l')
    actual = {p.name for p in folder.glob('*.onnx')}
    geometry.need(actual == {'det_10g.onnx', '2d106det.onnx'},
        'Official buffalo_l ONNX directory must contain exactly two pinned models; no extra loaded model')
    return sorted(actual)


def _cpu_source_pins():
    """Real earlier read-only physical snapshot, not an executed104 result."""
    snapshot = geometry.read(CPU_SOURCE_SNAPSHOT)
    geometry.need(snapshot['completed'] is True and snapshot['models_loaded'] is False
        and snapshot['remote_files_written'] == 0 and snapshot['processes_modified'] is False
        and not snapshot['tree_errors'], 'Actual clean read-only LP source snapshot required')
    tree = snapshot['LP_source_tree']
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/'third_party/LivePortrait/src').rglob('*.py')}
    geometry.need(len(tree) == 88 and actual == set(tree), 'Exact official88 Python source closure required')
    code = {}
    for name, pin in tree.items():
        ref = geometry.checked(dict(path=name, sha256=pin['sha256']))
        geometry.need(geometry.path_for(name).stat().st_size == pin['size_bytes'], 'Pinned official source size changed')
        code[name] = ref
    return code


def expected_metadata():
    """Clean CPU JSON/header/NPZ checks. No neural checkpoint deserialization."""
    geometry.need('torch' not in sys.modules, 'Metadata106 requires a clean no-Torch process')
    geometry.need(geometry.binding(geometry.__file__)['sha256'] == GEOMETRY_SHA
        and geometry.binding(motion031.__file__)['sha256'] == MOTION031_SHA, 'Exact006/031 pure helpers required')
    from . import val4_B01_spatial011 as metadata011
    geometry.need(geometry.binding(metadata011.__file__)['sha256'] == METADATA011_SHA,
        'Exact pure011 completed006 B01 template lineage required')
    original = metadata011.expected_plan()  # metadata only; never its E entry.
    train, end = geometry.read(TRAIN031), geometry.read(TRAIN031_END)
    geometry.need(train['schema'] == motion031.MANIFEST and end['schema'] == motion031.TERMINAL
        and end['completed'] is True and end['train_conditions'] == 66 and end['val_conditions'] == 0
        and end['training_updates'] == 0 and geometry.checked(end['manifest']) == geometry.checked(TRAIN031)
        and end['plan'] == train['plan'] and train['val_used_for_fit'] is False
        and train['val_arrays_read'] is False and train['test64_payloads_read'] is False
        and train['representation_schema'] == motion031.REPRESENTATION
        and geometry.checked(train['normalization']) == geometry.checked(NORM),
        'Genuine completed TRAIN66-only031 normalization required')
    norm = motion031.load_normalization(NORM)
    geometry.need(geometry.array_receipts(norm) == train['normalization_arrays'], 'Immutable031 arrays; no VAL refit')
    rows = train['records']
    geometry.need(len(rows) == 66 and all(r['split'] == 'train' for r in rows)
        and len({r['sample_id'] for r in rows}) == len({r['group_id'] for r in rows}) == 66,
        'Exactly original66 distinct TRAIN sample/group metadata')
    train_samples, train_groups = {r['sample_id'] for r in rows}, {r['group_id'] for r in rows}
    B_hashes = {r['arrays']['B_kp_source']['sha256'] for r in rows if r['b_id'] == 'B01'}
    geometry.need(len(B_hashes) == 1 and original['B_template_arrays']['B_kp_source']['sha256'] in B_hashes,
        'Original B01 template must equal immutable031 TRAIN template')
    selection = geometry.read(SELECTION)
    geometry.need(selection['schema'] == 'generalization_remaining20_selection_v1'
        and selection['frozen_source_selection'] is True and selection['formal_execution_plan'] is False
        and selection['fixed_denominator'] == 20 and selection['training_allowed'] is False
        and selection['no_VAL_teacher'] is True and selection['normalization_refit'] is False
        and selection['confirmation_cohort'] is False and selection['test64_payloads_read'] is False,
        'Exact reviewed20 metadata selection, no teacher/training/blind claim')
    old32 = geometry.read(selection['source_prepared_VAL32'])
    current = geometry.read(selection['current_VAL12_plan'])
    current_val = [dict(candidate_id=r['candidate_id'], sample_id=r['sample_id'], group_id=r['group_id'])
        for r in current['records'] if r['split'] == 'val']
    geometry.need(current_val == selection['excluded_current_VAL12'] and len(current_val) == 12,
        'Actual101 VAL12 metadata binds all twelve exclusions in original order')
    excluded = {r['sample_id'] for r in current_val}
    oldrows = sorted(old32['sources'], key=lambda r: r['selection_rank'])
    geometry.need(len(oldrows) == 32 and [r['selection_rank'] for r in oldrows] == list(range(32)),
        'Unchanged original32 complete source order')
    remaining = [r for r in oldrows if r['sample_id'] not in excluded]
    selected = selection['records']
    geometry.need(len(remaining) == len(selected) == 20
        and tuple(r['candidate_id'] for r in selected) == IDS
        and tuple(r['legacy_val32_rank'] for r in selected) == RANKS
        and tuple(r['selection_rank'] for r in selected) == tuple(range(20))
        and len({r['sample_id'] for r in selected}) == len({r['group_id'] for r in selected}) == 20,
        'Fixed remaining20 order; no quality-based omission, replacement or duplicate')
    split_ref = geometry.checked(old32['source_split'])
    split_rows = list(_walk(geometry.read(split_ref)))
    train_hashes = {r[k] for r in split_rows if r.get('sample_id') in train_samples
        for k in ('source_sha256', 'crop_sha256') if k in r}
    geometry.need(len(train_hashes) >= 66, 'Split must bind every TRAIN source/crop hash')
    cases = []
    from PIL import Image
    for candidate, old in zip(selected, remaining):
        source = old['source']; split_record = old['source_split_record']
        geometry.need(candidate['original_source_plan_record'] == old and old['status'] == 'prepared'
            and candidate['sample_id'] == old['sample_id'] and candidate['group_id'] == old['group_id']
            and candidate['split'] == old['split'] == 'val' and candidate['b_id'] == 'B01'
            and candidate['legacy_val32_rank'] == old['selection_rank']
            and candidate['sample_id'] not in train_samples and candidate['group_id'] not in train_groups
            and candidate['training_allowed'] is False and candidate['teacher_for_VAL'] is False
            and candidate['current_LP_E_ready'] is False and candidate['current_official_LP_crop_closed'] is False,
            'Own historical VAL source only, no source rebinding/TRAIN/teacher/legacy-E substitution')
        exact = [r for r in split_rows if r.get('sample_id') == candidate['sample_id']
            and r.get('source_sha256') == split_record['source_sha256']]
        geometry.need(exact and all(r.get('split') == 'val' and r.get('group_id') == candidate['group_id'] for r in exact),
            'Actual split binds selected VAL source/group/hash')
        A = geometry.checked(candidate['A_display_only'])
        A_original = geometry.checked(candidate['source_original'])
        prep = geometry.checked(dict(path=source['preparation_path'], sha256=source['preparation_sha256']))
        roi_ref = geometry.checked(source['source_roi_provenance'])
        geometry.need(A == geometry.checked(dict(path=source['image_path'], sha256=source['image_sha256']))
            and A_original == geometry.checked(dict(path=source['original_path'], sha256=source['original_sha256']))
            and A_original['sha256'] == split_record['source_sha256']
            and A_original['sha256'] not in train_hashes and split_record['crop_sha256'] not in train_hashes,
            'Actual own prepared/original bytes and TRAIN source/crop hash disjointness')
        geometry.need(geometry.read(roi_ref)['roi'] == source['source_roi'], 'Preserve legacy ROI provenance only')
        with Image.open(geometry.path_for(A['path'])) as image:
            geometry.need(image.mode == 'RGB' and image.size == (512, 512), 'Actual selected native RGB512 required')
        cases.append(dict(candidate_id=candidate['candidate_id'], sample_id=candidate['sample_id'],
            group_id=candidate['group_id'], split='val', b_id='B01', A_display_only=A, A_original=A_original,
            source_preparation=prep, legacy_source_roi_provenance=roi_ref, legacy_source_roi=source['source_roi'],
            source_split_record=split_record, selection_rank=candidate['selection_rank'],
            legacy_val32_rank=candidate['legacy_val32_rank'], teacher=None, teacher_fit_metrics='NA',
            training_allowed=False, current_LP_E=None, current_LP_delta=None,
            metadata_disjointness=dict(sample=True, group=True, original_hash=True, crop_hash=True),
            historical_validation_exposure=True, pristine_or_blind=False, confirmation_cohort=False,
            true_person_identity_disjointness_proved=False))
    code = dict(original['code'])
    for name, ref in _cpu_source_pins().items():
        geometry.need(name not in code or geometry.checked(code[name]) == ref,
            'Original006 and actual official CPU source pins must agree')
        code[name] = ref
    for name in ('course/clfa_direction_sft_v1/lp_spatial_condition006/prepare.py',
        'course/clfa_direction_sft_v1/motion_delta_film031/prepare.py',
        'course/bcanvas_motion_v1/prepare_pool32_cpu.py'):
        code[name] = geometry.binding(name)
    code[geometry.binding(__file__)['path']] = geometry.binding(__file__)
    crop_paths = ('weights/motion_teacher/insightface/models/buffalo_l/det_10g.onnx',
        'weights/motion_teacher/insightface/models/buffalo_l/2d106det.onnx',
        'weights/motion_teacher/liveportrait/landmark.onnx')
    crop_weights = {geometry.path_for(p).name: geometry.binding(p) for p in crop_paths}
    crop_spec = geometry.binding('weights/motion_teacher/crop_weights_verified.json')
    geometry.need({name: ref['sha256'] for name, ref in crop_weights.items()}
        == geometry.read(crop_spec)['sha256_by_name'], 'Verified exact three official ONNX weight pins')
    crop_directory = _check_crop_model_directory()
    geometry.need('torch' not in sys.modules, 'Metadata unexpectedly imported Torch')
    return dict(schema=META_SCHEMA, frozen=True, source=geometry.binding(__file__), selection=geometry.checked(SELECTION),
        original32=geometry.checked(selection['source_prepared_VAL32']), original_split=split_ref,
        current_VAL12_metadata=geometry.checked(selection['current_VAL12_plan']),
        original_TRAIN_manifest=geometry.checked(TRAIN031), original_TRAIN_terminal=geometry.checked(TRAIN031_END),
        normalization=geometry.checked(NORM), normalization_arrays=train['normalization_arrays'],
        normalization_refitted=False, VAL_fit=False, representation_schema=motion031.REPRESENTATION,
        cases=cases, fixed_denominator=20, budget=BUDGET, code=code, CPU_source_snapshot=geometry.checked(CPU_SOURCE_SNAPSHOT),
        B_template=original['B_template'], B_template_arrays=original['B_template_arrays'], shared_B_crop=original['shared_B_crop'],
        native_B=original['native_B'], reference_E_plan=original['reference_E_plan'], reference_E_terminal=original['reference_E_terminal'],
        motion_weights=original['motion_weights'], M_config=original['M_config'], stitching_config=original['stitching_config'],
        LP_commit=original['LP_commit'], expression_mask=original['expression_mask'], coordinates=original['coordinates'],
        crop_weights=crop_weights, crop_weights_spec=crop_spec,
        crop_model_directory_exact_names=crop_directory,
        crop_recipe=dict(flag_do_rot=False, det_thresh=.5, flag_force_cpu=True,
            required_provider='CPUExecutionProvider', own_input='A_display_only', legacy_ROI_used_for_crop=False),
        no_network=True, models_loaded=False, torch_imported=False, current_or_future_training_read=False,
        checkpoint=None, teacher=None, no_LP_RGB_rendering=True, test64_payloads_read=False,
        automatic_followup=False, quality_improvement_claimed=False)


def validate_metadata(reference):
    value = geometry.read(reference)
    geometry.need(value == expected_metadata(), 'Frozen106 exact20/source/split/B01/norm/official CPU pins changed')
    return value


def _inspect_crop(reference, case):
    receipt = geometry.read(reference)
    geometry.need(receipt['input'] == case['A_display_only'] and receipt['face_count'] == 1
        and receipt['rotation_removal'] is False and receipt['cached_before_new_LP_GPU_inference'] is True,
        'Own exact A official crop with absolute head rotation preserved')
    crop = geometry.inspect_crop(receipt)
    import numpy as np
    from PIL import Image
    with np.load(geometry.path_for(receipt['mapping']['path']), allow_pickle=False) as payload:
        lmk = payload['lmk_crop'].copy()
    geometry.need(lmk.shape == (203, 2) and bool(np.isfinite(lmk).all()), 'Actual finite own203 official landmarks')
    with Image.open(geometry.path_for(case['A_display_only']['path'])) as image:
        expected = np.asarray(image).copy()
    with Image.open(geometry.path_for(receipt['original']['path'])) as image:
        geometry.need(np.array_equal(expected, np.asarray(image)), 'Own original pixels equal exact selected A')
    return crop


def _install_network_guards(report):
    import socket
    previous = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection)
    report.update(network_attempts=0, network_guards_installed=True)
    def network(*args, **kwargs):
        report['network_attempts'] += 1
        raise RuntimeError('106 CPU cropping forbids network access and automatic downloads')
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = network
    return previous


def _install_model_guards(torch, report):
    previous = (torch.load, torch.nn.Module.__init__)
    report.update(torch_module_init_attempts=0, torch_checkpoint_load_attempts=0,
        torch_module_instances_initialized=0, blocked_torch_module_classes=[], CPU_model_loading_guards_installed=True)
    def checkpoint(*args, **kwargs):
        report['torch_checkpoint_load_attempts'] += 1
        raise RuntimeError('106 CPU cropping forbids every Torch checkpoint load')
    def module_init(module, *args, **kwargs):
        report['torch_module_init_attempts'] += 1
        report['blocked_torch_module_classes'].append(type(module).__module__+'.'+type(module).__qualname__)
        raise RuntimeError('106 CPU cropping forbids every Torch Module initialization')
    torch.load, torch.nn.Module.__init__ = checkpoint, module_init
    return previous


def _restore_model_guards(torch, previous, report):
    torch.load, torch.nn.Module.__init__ = previous
    report['CPU_model_loading_guards_restored'] = torch.load is previous[0] and torch.nn.Module.__init__ is previous[1]


def _restore_network_guards(previous, report):
    import socket
    socket.socket.connect, socket.socket.connect_ex, socket.create_connection = previous
    report['network_guards_restored'] = (socket.socket.connect is previous[0]
        and socket.socket.connect_ex is previous[1] and socket.create_connection is previous[2])


def prepare_crops(metadata_ref, output, *, root_authorized_source_sha):
    _authorize(root_authorized_source_sha)
    metadata = validate_metadata(metadata_ref)
    geometry.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Explicit CPU crop process must hide all GPUs')
    out = _exclusive(output); started = time.monotonic()
    report = dict(schema=CROP_SCHEMA, metadata=geometry.checked(metadata_ref), source=geometry.binding(__file__),
        producer_pid=os.getpid(), started_utc=_now(), completed=False, GPU_used=False, CUDA_initialized=False,
        LP_core_torch_models_loaded=False, teacher_images=0, training_updates=0, E_forwards=0,
        G_sampling=0, test64_payloads_read=False, normalization_refitted=False,
        records=[dict(candidate_id=cid, status='unattempted') for cid in IDS], automatic_followup=False)
    geometry.save_new(out/'execution_plan.json', report)
    guards = None; network_guards = None; old_threads = None; old_cv_threads = None
    try:
        network_guards = _install_network_guards(report)
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        geometry.need(not torch.cuda.is_initialized(), 'CPU ONNX must not initialize CUDA')
        old_threads, old_cv_threads = torch.get_num_threads(), cv2.getNumThreads()
        torch.set_num_threads(2); cv2.setNumThreads(2)
        guards = _install_model_guards(torch, report)
        sys.path.insert(0, str(ROOT/'.envs/motion_teacher_deps'))
        sys.path.insert(0, str(ROOT/'third_party/LivePortrait'))
        import onnxruntime
        from src.config.crop_config import CropConfig
        from src.utils.cropper import Cropper
        cfg = CropConfig(insightface_root=str(ROOT/'weights/motion_teacher/insightface'),
            landmark_ckpt_path=str(ROOT/'weights/motion_teacher/liveportrait/landmark.onnx'),
            flag_do_rot=False, det_thresh=.5)
        report['crop_model_directory_exact_names'] = _check_crop_model_directory()
        cropper = Cropper(crop_cfg=cfg, flag_force_cpu=True)
        providers = {n: m.session.get_providers() for n, m in cropper.face_analysis_wrapper.models.items()}
        providers['landmark203'] = cropper.human_landmark_runner.session.get_providers()
        report.update(providers=providers, CUDA_initialized_after_cropper=torch.cuda.is_initialized(),
            LP_class_definition_modules_imported=[name for name in FORBIDDEN_MODULES[1:] if name in sys.modules],
            LP_wrapper_module_imported='src.live_portrait_wrapper' in sys.modules,
            class_definitions_imported_is_model_execution=False,
            versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                opencv=cv2.__version__, onnxruntime=onnxruntime.__version__),
            actual_OpenCV_threads=cv2.getNumThreads(),
            crop_config=dict(dsize=cfg.dsize, scale=cfg.scale, vx_ratio=cfg.vx_ratio, vy_ratio=cfg.vy_ratio,
                flag_do_rot=cfg.flag_do_rot, det_thresh=cfg.det_thresh))
        geometry.need(providers and all(p == ['CPUExecutionProvider'] for p in providers.values())
            and not torch.cuda.is_initialized() and 'src.live_portrait_wrapper' not in sys.modules
            and report['torch_module_init_attempts'] == report['torch_checkpoint_load_attempts'] == report['network_attempts'] == 0,
            'Official CPU ONNX only; no Torch model/CUDA/wrapper/network')
        for case, row in zip(metadata['cases'], report['records']):
            folder = out/case['candidate_id']; folder.mkdir()
            row['status'] = 'attempted'
            try:
                with Image.open(geometry.path_for(case['A_display_only']['path'])) as image:
                    geometry.need(image.mode == 'RGB' and image.size == (512, 512), 'Exact selected RGB512')
                    rgb = np.asarray(image).copy()
                faces = cropper.face_analysis_wrapper.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    flag_do_landmark_2d_106=False, direction=cfg.direction, max_face_num=0)
                row['detected_face_count'] = len(faces)
                geometry.need(len(faces) == 1, 'Exactly one own selected face; no replacement source')
                value = cropper.crop_source_image(rgb, cfg)
                geometry.need(value is not None and value['img_crop'].shape == (512, 512, 3)
                    and value['img_crop_256x256'].shape == (256, 256, 3), 'Actual official512/256 crops')
                for name, pixels in (('original_RGB512.png', rgb), ('official_crop_RGB512.png', value['img_crop']),
                    ('official_crop_RGB256.png', value['img_crop_256x256'])):
                    with (folder/name).open('xb') as stream:
                        Image.fromarray(pixels).save(stream, format='PNG')
                with (folder/'mapping.npz').open('xb') as stream:
                    np.savez(stream, M_o2c=value['M_o2c'], M_c2o=value['M_c2o'], lmk_crop=value['lmk_crop'])
                receipt = dict(input=case['A_display_only'], original=geometry.binding(folder/'original_RGB512.png'),
                    crop512=geometry.binding(folder/'official_crop_RGB512.png'), crop256=geometry.binding(folder/'official_crop_RGB256.png'),
                    mapping=geometry.binding(folder/'mapping.npz'), M_o2c=value['M_o2c'].tolist(), M_c2o=value['M_c2o'].tolist(),
                    face_count=1, affine_origin='actual official CPU Cropper on this exact106 selected input',
                    cached_before_new_LP_GPU_inference=True, rotation_removal=False)
                geometry.save_new(folder/'receipt.json', receipt)
                row['receipt'] = geometry.binding(folder/'receipt.json')
                _inspect_crop(row['receipt'], case)
                row['status'] = 'completed'
            except BaseException as error:
                row.update(status='failed', error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
                raise  # fail closed; keep every later slot unattempted, never replace/retry.
            finally:
                geometry.save_new(folder/'case_result.json', row)
            geometry.need(not torch.cuda.is_initialized(), 'CPU crop initialized CUDA')
        geometry.need(all(r['status'] == 'completed' for r in report['records']), 'All fixed20 crops required')
        geometry.need(report['torch_module_init_attempts'] == report['torch_checkpoint_load_attempts']
            == report['network_attempts'] == 0 and not torch.cuda.is_initialized()
            and 'src.live_portrait_wrapper' not in sys.modules, 'No forbidden execution during crops')
        _check_refs(metadata)
        report['source_files_unchanged'] = True
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        if guards is not None:
            _restore_model_guards(torch, guards, report)
        if network_guards is not None:
            _restore_network_guards(network_guards, report)
        if old_threads is not None:
            torch.set_num_threads(old_threads); cv2.setNumThreads(old_cv_threads)
            report.update(CUDA_initialized=torch.cuda.is_initialized(),
                thread_settings_restored=torch.get_num_threads() == old_threads and cv2.getNumThreads() == old_cv_threads)
        report.update(finished_utc=_now(), elapsed_seconds=time.monotonic()-started,
            completed_cases=sum(r['status'] == 'completed' for r in report['records']),
            failed_cases=sum(r['status'] == 'failed' for r in report['records']),
            unattempted_cases=sum(r['status'] == 'unattempted' for r in report['records']))
        report['completed'] = ('error' not in report and report.get('source_files_unchanged') is True
            and report['completed_cases'] == 20 and report['failed_cases'] == report['unattempted_cases'] == 0
            and report.get('CPU_model_loading_guards_restored') is True and report.get('network_guards_restored') is True
            and report.get('thread_settings_restored') is True and report['CUDA_initialized'] is False)
        if report['completed']:
            manifest = dict(schema=CROP_MANIFEST, source=geometry.binding(__file__), metadata=report['metadata'],
                fixed_denominator=20, cases=[dict(case, own_crop_receipt=row['receipt'])
                    for case, row in zip(metadata['cases'], report['records'])],
                completed=True, official_CPU_only=True, E_conditions_ready=False, new_E_forwards=0,
                future_E_requires_separate_new_source_and_root_launch=True,
                terminal_path=(out/'terminal_report.json').relative_to(ROOT).as_posix(), automatic_followup=False)
            try:
                geometry.save_new(out/'manifest.json', manifest)
                report['manifest'] = geometry.binding(out/'manifest.json')
            except BaseException as error:
                report.update(completed=False, publication_error=type(error).__name__+': '+str(error))
        geometry.save_new(out/'terminal_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze-metadata', action='store_true')
    mode.add_argument('--prepare-crops', action='store_true')
    for name in ('out', 'metadata', 'metadata-sha', 'root-authorized-source-sha'):
        parser.add_argument('--'+name)
    args = parser.parse_args()
    geometry.need('torch' not in sys.modules, '106 starts in a clean no-Torch process')
    geometry.need(bool(args.metadata) == bool(args.metadata_sha), 'Metadata path and actual SHA required together')
    if args.freeze_metadata or args.prepare_crops:
        _authorize(args.root_authorized_source_sha)
        geometry.need(args.out, 'Explicit separate exclusive output required')
    if args.freeze_metadata:
        geometry.need(not args.metadata, 'Metadata freeze has no future artifact input')
        value = expected_metadata(); out = _exclusive(args.out)
        geometry.save_new(out/'metadata.json', value)
        result = dict(metadata=geometry.binding(out/'metadata.json'), models_loaded=False, torch_imported=False)
    elif args.prepare_crops:
        geometry.need(args.metadata, 'Crops consume exact completed frozen metadata')
        value = prepare_crops(dict(path=args.metadata, sha256=args.metadata_sha), args.out,
            root_authorized_source_sha=args.root_authorized_source_sha)
        print(json.dumps(dict(completed=value['completed'], completed_cases=value['completed_cases'],
            failed_cases=value['failed_cases'], unattempted_cases=value['unattempted_cases']), ensure_ascii=True))
        return 0 if value['completed'] else 1
    else:
        geometry.need(not any((args.out, args.metadata, args.root_authorized_source_sha)),
            'Default106 is source-only readiness; choose an explicit phase')
        result = dict(prepared_only=True, source=geometry.binding(__file__), selection=SELECTION,
            fixed_denominator=20, candidate_ids=IDS, implemented_phases=['metadata', 'official_CPU_own_crop'],
            E_extraction_implemented=False, G_sampling_implemented=False, budget=BUDGET,
            image_pixels_read=False, models_loaded=False, torch_imported=False, network=False,
            files_written=0, test64_payloads_read=False, automatic_followup=False)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
