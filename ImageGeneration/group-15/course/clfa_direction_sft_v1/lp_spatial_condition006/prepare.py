"""Two actual LP-motion conditions; default is CPU readiness, never inference.

Only root --execute instantiates frozen M and the stitching subnetwork. No LP
appearance/warp/RGB generator, SD2, VAE, optimizer, training or sampling is used.
LP implicit coordinates are a representation convention, not pixel landmarks.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
NS = ROOT / 'outputs/course/clfa_direction_sft_v1'
LEGACY_ROOT = '/home/jihb/人工智能大作业/'
IDS = ('LP32_003', 'LP32_005')
COMMIT = '9b294b3d0536135442ea73cb01e6cb3ca7029dd3'
TEACHER_PLAN = ('outputs/course/bcanvas_motion_v1/lp_official_pool32_release_plan001/plan.json',
                '8d7fbf1eeef0fd4bbc2637d658424efa2ca47a0433fcb8130276b38758d626a1')
PAIR_PLAN = ('outputs/course/clfa_direction_sft_v1/LP66_pair_condition_sft004_plan001/plan.json',
             'f81e45cdcf0848ed706ddc8e54809f1fb8931b7391a864997fb13c4752c8f3ae')
TEACHER_CODE_SHA = '890f51877d0c12da2a98d5a4fcfafc9e8e2f82804e9634ed06d724ae3034998e'
SCHEMA = 'LPspatial_condition006_two_case_plan_v1'
TERMINAL = 'LPspatial_condition006_actual_terminal_v1'
EXP_FULL = (1, 2, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
SIGMA = .04


def need(value, message):
    if not value:
        raise ValueError(message)


def path_for(value):
    text = str(value).replace('\\', '/')
    if text.startswith(LEGACY_ROOT):
        text = text[len(LEGACY_ROOT):]
    p = Path(text)
    p = (p if p.is_absolute() else ROOT / p).resolve()
    need(p.is_relative_to(ROOT.resolve()), 'Every artifact must remain in this project')
    return p


def file_sha(path):
    h = hashlib.sha256()
    with path_for(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def binding(path):
    p = path_for(path)
    return dict(path=p.relative_to(ROOT.resolve()).as_posix(), sha256=file_sha(p))


def checked(ref):
    need(isinstance(ref, dict) and file_sha(ref['path']) == ref['sha256'], 'Bound file bytes changed')
    return binding(ref['path'])


def read(ref):
    checked(ref)
    return json.loads(path_for(ref['path']).read_text(encoding='utf8'))


def save_new(path, value):
    p = path_for(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def array_sha(value):
    import numpy as np
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
                          + value.tobytes()).hexdigest()


def array_receipts(arrays, allow_nonfinite=False):
    import numpy as np
    rows = {}
    for name, value in arrays.items():
        a = np.asarray(value)
        finite = bool(np.isfinite(a).all())
        need(a.dtype != object and (finite or allow_nonfinite), 'Only finite non-object formal arrays may be saved')
        rows[name] = dict(shape=list(a.shape), dtype=str(a.dtype), sha256=array_sha(a))
        if allow_nonfinite: rows[name]['finite'] = finite
    return rows


def expression_mask():
    import numpy as np
    mask = np.zeros((21, 3), dtype=np.bool_)
    mask[list(EXP_FULL), :] = True
    mask[3:5, 1] = True
    mask[5, 2] = mask[8, 2] = True
    mask[9, 1:] = True
    need(int(mask.sum()) == 45, 'Exact teacher45 expression coordinates required')
    return mask


def select_expression(A_exp, B_exp):
    import numpy as np
    a, b = np.asarray(A_exp), np.asarray(B_exp)
    need(a.shape == b.shape == (1, 21, 3), 'Exact21-point expression arrays required')
    result = b.copy()
    mask = expression_mask()
    result[:, mask] = a[:, mask]
    return result


def crop_heatmaps(points, size=512, sigma=SIGMA):
    import numpy as np
    p = np.asarray(points, dtype=np.float32)
    need(p.shape == (1, 21, 3) and bool(np.isfinite(p).all()) and size >= 2 and sigma > 0,
         'Finite21x3 implicit points and a fixed nondegenerate grid required')
    axis = np.linspace(-1., 1., size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing='xy')
    distance = (x[None] - p[0, :, 0, None, None]) ** 2 + (y[None] - p[0, :, 1, None, None]) ** 2
    H = np.exp(np.float32(-.5 / (sigma * sigma)) * distance).astype(np.float32)
    return np.ascontiguousarray(np.concatenate((H, H * p[0, :, 2, None, None]), axis=0))


def inverse_affine_heatmaps(crop, M_o2c, output_size=512):
    """B-output pixels -> original LP crop pixels; zero border, no point clamp."""
    import numpy as np
    maps = np.asarray(crop, dtype=np.float32)
    M = np.asarray(M_o2c, dtype=np.float64)
    need(maps.ndim == 3 and M.shape == (3, 3) and np.array_equal(M[2], [0., 0., 1.]),
         'CHW maps and the exact official affine required')
    yy, xx = np.mgrid[:output_size, :output_size]
    sx = M[0, 0] * xx + M[0, 1] * yy + M[0, 2]
    sy = M[1, 0] * xx + M[1, 1] * yy + M[1, 2]
    x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    dx, dy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
    result = np.zeros((maps.shape[0], output_size, output_size), dtype=np.float32)
    for xo, yo, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                           (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
        ix, iy = x0+xo, y0+yo
        keep = (ix >= 0) & (iy >= 0) & (ix < maps.shape[2]) & (iy < maps.shape[1])
        result[:, keep] += maps[:, iy[keep], ix[keep]] * weight[keep][None]
    return np.ascontiguousarray(result)


def area_pyramid(full):
    import numpy as np
    need(full.shape == (42, 512, 512), 'Actual42-channel B512 condition required')
    result = {}
    for size in (64, 32, 16, 8):
        factor = 512 // size
        result['condition_B' + str(size)] = np.ascontiguousarray(
            full.reshape(42, size, factor, size, factor).mean(axis=(2, 4), dtype=np.float32)[None])
    return result


def safe_weight_metadata(ref):
    """Inspect serialization metadata only: never torch.load or construct nn.Module."""
    import torch
    checked(ref)
    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path_for(ref['path']))
    need(not unsafe, 'Pinned motion checkpoint contains non-allowlisted pickle globals')
    return dict(checkpoint=checked(ref), unsafe_globals=unsafe, tensor_payload_loaded=False,
                neural_model_instantiated=False, torch_version=str(torch.__version__))


def inspect_crop(row):
    import numpy as np
    from PIL import Image
    result = {k: checked(row[k]) for k in ('input', 'original', 'crop512', 'crop256', 'mapping')}
    for key, size in (('input', 512), ('original', 512), ('crop512', 512), ('crop256', 256)):
        with Image.open(path_for(result[key]['path'])) as image:
            need(image.mode == 'RGB' and image.size == (size, size), 'Exact cached RGB crop shape required')
    with np.load(path_for(result['mapping']['path']), allow_pickle=False) as stored:
        matrices = {key: np.asarray(row[key]) for key in ('M_c2o', 'M_o2c')}
        need(all(np.array_equal(stored[k], matrices[k]) for k in matrices), 'Actual crop affine differs from frozen plan')
    need(np.allclose(matrices['M_o2c'] @ matrices['M_c2o'], np.eye(3), atol=1e-4), 'Crop affine inverse mismatch')
    result.update({k: v.tolist() for k, v in matrices.items()})
    result['coordinate_evidence'] = dict(crop_size=512, official_affine_origin=row['affine_origin'],
        crop_center_pixel=[255.5, 255.5],
        crop_center_in_original=(matrices['M_c2o'] @ [255.5, 255.5, 1.])[:2].tolist())
    return result


def expected_plan():
    import numpy as np
    import yaml
    teacher_ref = dict(path=TEACHER_PLAN[0], sha256=TEACHER_PLAN[1]); teacher = read(teacher_ref)
    pair_ref = dict(path=PAIR_PLAN[0], sha256=PAIR_PLAN[1]); pair = read(pair_ref)
    selected = [next(c for c in teacher['cases'] if c['candidate_id'] == cid) for cid in IDS]
    need(tuple(pair['source_order']) == IDS and all(c['b_id'] == 'B01' and c['Arow']['split'] == 'train' for c in selected),
         'Only these same two TRAIN A cases and shared B01 may be prepared')
    manifest_ref = checked(pair['prepared_cache_manifest']); manifest = read(manifest_ref)
    native = [next(r for r in manifest['records'] if r['candidate_id'] == cid) for cid in IDS]
    need(native[0]['B_context'] == native[1]['B_context'], 'Both cases must reuse identical native B context')
    B_context_ref = checked(native[0]['B_context']); B_context = read(B_context_ref)
    B_native = dict(receipt=B_context_ref, condition=checked(B_context['condition']), mask=checked(B_context['mask']),
        B_input=checked(B_context['B_input']), B_concat_sha256=B_context['B_concat_sha256'],
        B_latent_sha256=B_context['B_latent_sha256'], mask_sha256=B_context['mask_sha256'])
    B_crop = inspect_crop(selected[0]['B_crop'])
    need(selected[0]['B_crop'] == selected[1]['B_crop'] and B_crop['input'] == B_native['B_input'], 'Shared B crop/native image roles differ')
    paste_mask = checked(teacher['official_pasteback_mask'])
    weights = {Path(r['path']).name: checked(r) for r in teacher['LP_weights']
               if Path(r['path']).name in ('motion_extractor.pth', 'stitching_retargeting_module.pth')}
    need(len(weights) == 2, 'Only the exact old M/stitching checkpoints required')
    metadata = {k: safe_weight_metadata(v) for k, v in weights.items()}
    code_names = ['course/clfa_direction_sft_v1/lp_spatial_condition006/__init__.py',
        'course/clfa_direction_sft_v1/lp_spatial_condition006/prepare.py',
        'course/bcanvas_motion_v1/generate_lp_official.py', 'course/clfa_direction_sft_v1/runtime.py',
        'course/diffusion_sft_v1/resource.py',
        'third_party/LivePortrait/src/config/models.yaml', 'third_party/LivePortrait/src/modules/motion_extractor.py',
        'third_party/LivePortrait/src/modules/convnextv2.py', 'third_party/LivePortrait/src/modules/util.py',
        'third_party/LivePortrait/src/modules/stitching_retargeting_network.py',
        'third_party/LivePortrait/src/utils/camera.py', 'third_party/LivePortrait/src/live_portrait_wrapper.py']
    code = {p: binding(p) for p in code_names}
    need(code['course/bcanvas_motion_v1/generate_lp_official.py']['sha256'] == TEACHER_CODE_SHA, 'Original teacher source changed')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path_for('third_party/LivePortrait'), text=True).strip()
    need(commit == COMMIT, 'Same pinned LP commit required')
    config = yaml.safe_load(path_for('third_party/LivePortrait/src/config/models.yaml').read_text())['model_params']
    M_config = config['motion_extractor_params']; S_config = config['stitching_retargeting_module_params']['stitching']
    need(M_config == dict(num_kp=21, backbone='convnextv2_tiny')
        and S_config == dict(input_size=126, hidden_sizes=[128,128,64], output_size=65), 'Exact native M/stitching architecture required')
    cases = []
    for item in selected:
        cid = item['candidate_id']; receipt_ref = binding('outputs/course/bcanvas_motion_v1/lp_official_pool32_run001/' + cid + '/receipt.json')
        receipt = read(receipt_ref)
        need(receipt['status'] == 'generated' and receipt['input_crop_plan']['sha256'] == TEACHER_PLAN[1]
             and receipt['B_M_c2o'] == B_crop['M_c2o'] and receipt['LP_commit'] == COMMIT, 'Actual teacher provenance differs')
        A_crop = inspect_crop(item['A_crop'])
        need(A_crop['input']['sha256'] == receipt['Arow']['source']['image_sha256'], 'Own A crop role mismatch')
        reference = binding('outputs/course/bcanvas_motion_v1/lp_official_pool32_run001/' + cid + '/motion_diagnostic.npz')
        cases.append(dict(candidate_id=cid, sample_id=item['sample_id'], b_id='B01', A_crop=A_crop,
            teacher_receipt=receipt_ref, supervision_target_metadata_only=receipt['output'],
            old_unbound_motion_reference=reference, reference_not_a_condition_source=True))
    return dict(schema=SCHEMA, frozen=True, source=code[code_names[1]], code=code, LP_commit=COMMIT,
        teacher_plan=teacher_ref, pair_plan=pair_ref, native_prepared_manifest=manifest_ref,
        cases=cases, shared_B_crop=B_crop, native_B=B_native, teacher_pasteback_mask=paste_mask,
        motion_weights=weights, safe_checkpoint_metadata=metadata, M_config=M_config, stitching_config=S_config,
        expression_mask=expression_mask().astype(np.int8).tolist(), A_selected_expression_count=45,
        coordinates=dict(native_grid='LP learned3D right-down-in; normalized[-1,1] corner grid',
            not_physical_landmarks=True, optical_calibration_proved=False,
            crop_pixel_xy='(implicit_xy+1)*(512-1)/2; representation convention, not a calibrated optical projection',
            sigma_normalized=SIGMA, crop_heatmap_size=512, channels='21 H then21 zH, no clipping of implicit points',
            inverse_affine='B_M_o2c maps each B512 output pixel to LP crop512 sample; bilinear zero border',
            pyramid='B512 area means to64/32/16/8; no new VAE encoding'),
        formal_A_export=['pitch','yaw','roll','rotation','selected_expression45','translation_xy'],
        discarded_A_fields=['canonical kp','scale','unused18 expression coordinates','appearance/RGB features'],
        budget=dict(M_forwards=3, stitching_forwards=2, actual_conditions=2, SD2_UNet=0, VAE=0,
            appearance=0, warp=0, LP_RGB_generator=0, optimizer=0, training_updates=0, sampling=0, new_teacher_images=0),
        no_Xprime_decoding=True, old_motion_NPZ_used_only_after_new_condition_saved=True,
        identity_independence_proved=False, two_TRAIN_cases_only=True, automatic_followup=False, val_or_test_used=False)


def validate_plan(ref):
    plan = read(ref)
    need(plan == expected_plan(), 'Frozen condition source/input/coordinate contract changed')
    return plan


def save_arrays(path, arrays, allow_nonfinite=False):
    import numpy as np
    receipts = array_receipts(arrays, allow_nonfinite=allow_nonfinite)
    p = path_for(path)
    need(not p.exists(), 'Never overwrite an actual tensor cache')
    with p.open('xb') as stream:
        np.savez(stream, **arrays)
    return dict(file=binding(p), arrays=receipts)


def load_condition(record):
    """Read only the four SHA-bound NCHW maps as NumPy FP32 CPU arrays."""
    import numpy as np
    checked(record['condition'])
    result = {}
    need(set(record['maps']) == {'64','32','16','8'}, 'Exact four spatial map scales required')
    with np.load(path_for(record['condition']['path']), allow_pickle=False) as payload:
        for text, meta in record['maps'].items():
            size = int(text); key = 'condition_B' + text
            need(meta['key'] == key, 'Only formal spatial map keys may enter G')
            value = np.ascontiguousarray(payload[key])
            need(value.shape == (1,42,size,size) and value.dtype == np.float32
                 and bool(np.isfinite(value).all()) and meta['shape'] == list(value.shape)
                 and meta['dtype'] == str(value.dtype) and array_sha(value) == meta['sha256'],
                 'Actual condition map shape/dtype/finite/SHA mismatch')
            result[size] = value.copy()
    return result


def validate_manifest(manifest_ref, terminal_ref):
    """Require both the published cache and its final execution closure."""
    manifest = read(manifest_ref); terminal = read(terminal_ref)
    need(manifest.get('schema') == 'LPspatial_condition006_actual_manifest_v1'
         and terminal.get('schema') == TERMINAL and terminal.get('completed') is True
         and terminal.get('manifest') == checked(manifest_ref)
         and checked(terminal_ref)['path'] == manifest['final_execution_terminal_path']
         and terminal['extraction_terminal'] == manifest['extraction_terminal'],
         'Completed final execution terminal must bind this exact manifest')
    extraction = read(manifest['extraction_terminal'])
    plan = read(manifest['plan'])
    need(plan.get('schema') == SCHEMA and plan['source'] == manifest['source'], 'Exact extraction source plan required')
    checked(manifest['source'])
    need(extraction.get('phase') == 'frozen_M_stitching_extraction_complete'
         and extraction.get('completed') is True and extraction['plan'] == terminal['plan'] == manifest['plan']
         and extraction['frozen_unchanged'] is True and terminal['frozen_unchanged'] is True
         and (terminal['M_forwards'],terminal['stitching_forwards']) == (3,2)
         and all(terminal[k] == 0 for k in ('SD2_UNet','VAE','appearance','warp','LP_RGB_generator','training_updates','sampling','Xprime_decodes'))
         and not terminal['optimizer_created'] and not any(k in terminal for k in ('error','frozen_check_error')),
         'Actual extraction provenance and exact zero-training budgets required')
    need(tuple(r['candidate_id'] for r in manifest['records']) == IDS, 'Only these exact two TRAIN conditions allowed')
    actual = {r['candidate_id']:r for r in extraction['records']}
    for record in manifest['records']:
        row = actual[record['candidate_id']]
        need(row['status'] == 'completed' and record['condition'] == row['formal_condition']['file'],
             'Manifest conditions must be the actually extracted files')
        for size, meta in record['maps'].items():
            expected = dict(key='condition_B'+size, **row['formal_condition']['arrays']['condition_B'+size])
            need(meta == expected, 'Manifest map SHA/shape must match actual extraction')
    return manifest


def frozen_sha(modules):
    h = hashlib.sha256()
    for prefix, module in sorted(modules.items()):
        for name, value in sorted(module.state_dict().items()):
            a = value.detach().cpu().contiguous().numpy()
            h.update((prefix + '/' + name + '|' + array_sha(a)).encode())
    return h.hexdigest()


def execute(plan_ref, output):
    plan = validate_plan(plan_ref)
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
         and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'Root-only original GPU0 environment required')
    out = path_for(output); need(out.parent == NS.resolve(), 'Exclusive direct new namespace required'); out.mkdir(exist_ok=False)
    report = dict(schema=TERMINAL, plan=plan_ref, completed=False, producer_pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), M_forwards=0, stitching_forwards=0,
        neural_models_loaded=[], SD2_UNet=0, VAE=0, appearance=0, warp=0, LP_RGB_generator=0,
        training_updates=0, optimizer_created=False, sampling=0, Xprime_decodes=0,
        automatic_followup=False, val_or_test_used=False,
        records=[dict(candidate_id=cid, status='unattempted') for cid in IDS])
    save_new(out/'execution_plan.json', report)
    started = time.monotonic(); modules = {}; before = None; handles = []
    try:
        import numpy as np
        import torch
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        sys.path.insert(0, str(path_for('third_party/LivePortrait')))
        from src.modules.motion_extractor import MotionExtractor
        from src.modules.stitching_retargeting_network import StitchingRetargetingNetwork
        from src.utils.camera import headpose_pred_to_degree, get_rotation_matrix
        guard = ResourceGuard(out/'resources')
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        with guard.work('load_only_frozen_M_and_stitching', gpu_compute=False), torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261029)
            M = MotionExtractor(**plan['M_config']); S = StitchingRetargetingNetwork(**plan['stitching_config'])
            M.load_state_dict(torch.load(path_for(plan['motion_weights']['motion_extractor.pth']['path']), map_location='cpu', weights_only=True), strict=True)
            s_state = torch.load(path_for(plan['motion_weights']['stitching_retargeting_module.pth']['path']), map_location='cpu', weights_only=True)['retarget_shoulder']
            S.load_state_dict({(n[7:] if n.startswith('module.') else n): v for n, v in s_state.items()}, strict=True)
            del s_state
            modules = {'M': M.eval().requires_grad_(False).cuda(), 'stitching': S.eval().requires_grad_(False).cuda()}
            before = frozen_sha(modules)
        report.update(neural_models_loaded=['M','stitching_only'], frozen_before=before)
        for label, module in modules.items():
            def count(mod, args, *, label=label):
                report['M_forwards' if label == 'M' else 'stitching_forwards'] += 1
            handles.append(module.register_forward_pre_hook(count))

        def extract(crop, is_A):
            with Image.open(path_for(crop['crop256']['path'])) as image:
                pixels = np.asarray(image).copy()
            x = torch.from_numpy(pixels[None].astype(np.float32)/255.).permute(0,3,1,2).cuda()
            raw = M(x)
            need(set(raw) == {'pitch','yaw','roll','t','exp','scale','kp'}, 'Exact original M fields required')
            refined = {k: headpose_pred_to_degree(raw[k])[:,None] for k in ('pitch','yaw','roll')}
            refined['rotation'] = get_rotation_matrix(refined['pitch'],refined['yaw'],refined['roll'])
            if is_A:
                mask = torch.as_tensor(expression_mask(), device=x.device)
                refined['selected_expression45'] = raw['exp'].reshape(1,21,3)[:,mask].clone()
                refined['translation_xy'] = raw['t'][:,:2].clone()
            else:
                refined.update(canonical_kp=raw['kp'].reshape(1,21,3), expression=raw['exp'].reshape(1,21,3),
                    scale=raw['scale'], translation_xy=raw['t'][:,:2].clone())
            need(all(bool(v.isfinite().all()) and v.dtype == torch.float32 for v in refined.values()), 'Finite FP32 motion fields required')
            return refined

        with guard.work('extract_only_B_motion_template'), torch.inference_mode():
            B = extract(plan['shared_B_crop'], False)
            kp_source = B['canonical_kp'] @ B['rotation'] + B['expression']
            kp_source *= B['scale'][...,None]
            kp_source[:,:,:2] += B['translation_xy'][:,None,:]
        B_arrays = {'B_'+k: v.detach().cpu().numpy().copy() for k,v in B.items()}
        B_arrays['B_kp_source'] = kp_source.detach().cpu().numpy().copy()
        report['B_template'] = save_arrays(out/'B_template.npz', B_arrays)
        mask = torch.as_tensor(expression_mask(), device='cuda:0')
        for case, row in zip(plan['cases'], report['records']):
            row['status'] = 'attempted'; arrays = dict(B_arrays); receipt_path = out/(case['candidate_id']+'_receipt.json')
            try:
                with guard.work('motion_condition_'+case['candidate_id']), torch.inference_mode():
                    A = extract(case['A_crop'], True)
                    used = B['expression'].clone(); used[:,mask] = A['selected_expression45']
                    translation = torch.cat((A['translation_xy'], torch.zeros((1,1),device='cuda:0')),dim=1)
                    pre = B['scale'][...,None]*(B['canonical_kp'] @ A['rotation'] + used) + translation[:,None,:]
                    stitch_delta = S(torch.cat((kp_source.reshape(1,-1),pre.reshape(1,-1)),dim=1))
                    need(stitch_delta.shape == (1,65), 'Exact original stitching63+xy output required')
                    post = pre.clone(); post += stitch_delta[:,:63].reshape(1,21,3); post[:,:,:2] += stitch_delta[:,63:].reshape(1,1,2)
                    arrays.update({'A_'+k: v.detach().cpu().numpy().copy() for k,v in A.items()})
                    arrays.update(used_expression=used.cpu().numpy().copy(), A_translation_z_zero=translation.cpu().numpy().copy(),
                        pre_stitch_D=pre.cpu().numpy().copy(), stitching_delta=stitch_delta.cpu().numpy().copy(), post_stitch_D=post.cpu().numpy().copy())
                arrays['expression_coordinate_mask'] = expression_mask().astype(np.int8)
                arrays['B_M_c2o'] = np.asarray(plan['shared_B_crop']['M_c2o'],dtype=np.float64)
                arrays['B_M_o2c'] = np.asarray(plan['shared_B_crop']['M_o2c'],dtype=np.float64)
                arrays['condition_LPcrop512'] = crop_heatmaps(arrays['post_stitch_D'])
                arrays['condition_B512'] = inverse_affine_heatmaps(arrays['condition_LPcrop512'],arrays['B_M_o2c'])
                arrays.update(area_pyramid(arrays['condition_B512']))
                row['formal_condition'] = save_arrays(out/(case['candidate_id']+'_condition.npz'), arrays)
                # Reference is read only AFTER independent formal condition bytes are saved.
                with np.load(path_for(case['old_unbound_motion_reference']['path']), allow_pickle=False) as old:
                    pairs = {'A_rotation':'A_rotation','used_expression':'used_expression',
                             'A_translation_z_zero':'A_translation','B_scale':'T_scale'}
                    row['old_unbound_reference_comparison_only'] = {new: dict(
                        exact=bool(np.array_equal(arrays[new],old[old_key])),
                        max_abs=float(np.abs(arrays[new].astype(np.float64)-old[old_key]).max())) for new,old_key in pairs.items()}
                row.update(status='completed', actual_condition_shape=[1,42,64,64],
                    A_kp_scale_appearance_exported=False, Xprime_to_condition=False,
                    condition_coordinate_semantics=plan['coordinates'], input_binding=case)
            except BaseException as error:
                row.update(status='failed', error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
                try: row['available_partial_tensors'] = save_arrays(out/(case['candidate_id']+'_partial.npz'), arrays, allow_nonfinite=True)
                except BaseException as partial_error: row['partial_save_error'] = type(partial_error).__name__+': '+str(partial_error)
                raise
            finally:
                save_new(receipt_path, dict(plan=plan_ref, **row)); row['receipt'] = binding(receipt_path)
        need(report['M_forwards'] == 3 and report['stitching_forwards'] == 2 and all(r['status']=='completed' for r in report['records']), 'Exact three M/two stitching/two condition budget required')
        after = frozen_sha(modules)
        need(after == before and all(not m.training and all(not p.requires_grad and p.grad is None for p in m.parameters()) for m in modules.values()), 'M/stitching must remain frozen exactly')
        report.update(completed=True, frozen_after=after, frozen_unchanged=True)
        extraction_path = out/'extraction_terminal.json'
        save_new(extraction_path, dict(report, phase='frozen_M_stitching_extraction_complete'))
        extraction_ref = binding(extraction_path)
        manifest_records = []
        for case, row in zip(plan['cases'], report['records']):
            maps = {str(size):dict(key='condition_B'+str(size),
                    **row['formal_condition']['arrays']['condition_B'+str(size)]) for size in (64,32,16,8)}
            manifest_records.append(dict(candidate_id=case['candidate_id'],sample_id=case['sample_id'],b_id='B01',
                condition=row['formal_condition']['file'],maps=maps,receipt=row['receipt'],
                Xprime_to_condition=False,A_kp_scale_appearance_exported=False))
        manifest_path = out/'manifest.json'
        save_new(manifest_path,dict(schema='LPspatial_condition006_actual_manifest_v1',plan=plan_ref,
            source=plan['source'],records=manifest_records,B_template=report['B_template'],native_B=plan['native_B'],
            extraction_terminal=extraction_ref,
            final_execution_terminal_path=(out/'terminal_report.json').relative_to(ROOT).as_posix(),
            coordinate_semantics=plan['coordinates'],only_two_TRAIN_cases=True,
            no_Xprime_to_condition=True,no_LP_RGB_rendering=True,automatic_followup=False))
        report.update(extraction_terminal=extraction_ref,manifest=binding(manifest_path))
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        for handle in handles: handle.remove()
        if modules and before is not None and 'frozen_after' not in report:
            try:
                report.update(frozen_after=frozen_sha(modules), frozen_unchanged=frozen_sha(modules)==before)
            except BaseException as error: report['frozen_check_error'] = type(error).__name__+': '+str(error)
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
            completed_cases=sum(r['status']=='completed' for r in report['records']),
            failed_cases=sum(r['status']=='failed' for r in report['records']),
            unattempted_cases=sum(r['status']=='unattempted' for r in report['records']), diagnostic_hooks_removed=True)
        save_new(out/'terminal_report.json', report)
    return report, binding(out/'terminal_report.json')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--freeze-plan',type=Path); parser.add_argument('--readiness-out',type=Path)
    parser.add_argument('--execute',action='store_true'); parser.add_argument('--plan',type=Path)
    parser.add_argument('--plan-sha'); parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    need(not(args.execute and (args.freeze_plan or args.readiness_out)), 'One explicit mode required')
    if not args.execute: os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.execute:
        need(args.plan is not None and args.plan.is_absolute() and args.plan_sha and args.out is not None and args.out.is_absolute(), 'Explicit absolute frozen plan/output and SHA required')
        report, terminal=execute(dict(path=str(args.plan),sha256=args.plan_sha),args.out)
        print(json.dumps(dict(completed=report['completed'],terminal=terminal,M_forwards=report['M_forwards'],stitching_forwards=report['stitching_forwards'])),flush=True)
        return 0 if report['completed'] else 1
    plan=expected_plan()
    summary=dict(prepared_only=True,models_loaded=False,GPU_used=False,neural_weights_loaded=False,
        CUDA_initialized=sys.modules['torch'].cuda.is_initialized(),
        source=plan['source'],cases=list(IDS),budget=plan['budget'],safe_checkpoint_metadata=plan['safe_checkpoint_metadata'],
        coordinate_semantics=plan['coordinates'],formal_condition_cache_created=False,automatic_followup=False)
    if args.freeze_plan:
        out=path_for(args.freeze_plan); need(out.parent==NS.resolve(),'Direct new plan namespace required'); out.mkdir(exist_ok=False)
        save_new(out/'plan.json',plan); summary['frozen_plan']=binding(out/'plan.json')
    if args.readiness_out:
        out=path_for(args.readiness_out); need(out.parent==NS.resolve(),'Direct new readiness namespace required'); out.mkdir(exist_ok=False)
        save_new(out/'plan_preview.json',plan); save_new(out/'readiness.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
