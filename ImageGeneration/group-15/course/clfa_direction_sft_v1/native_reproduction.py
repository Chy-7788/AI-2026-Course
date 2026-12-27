"""CPU-only numerical reproduction checks; no model or sampler imports.

The original native run has no noise trace. Exact trace comparisons explicitly
use the retained failed preflight001, never a fabricated original-run trace.
"""
from __future__ import annotations

from pathlib import Path
from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, sha

SCHEMA = 'clfa_direction_native003_numerical_reproduction_v2'
TRACE_FIELDS = ('seed', 'FaRL_on', 'A_RGB_reads', 'A_RGB_to_UNet', 'A_VAE_encodes',
    'E_sha256', 'E_row_sha256', 'E_applied_to_uc_and_c', 'B_concat_sha256', 'B_latent_sha256',
    'mask_sha256', 'empty_text_sha256', 'source_B_tensor_sha256', 'target_A_tensor_sha256',
    'initial_noise_sha256', 'initial_latent_sha256', 'step_noise_sha256', 'timesteps',
    'UNet_calls', 'zero_correction_calls', 'CFG', 'eta', 'hard_sampler_projection',
    'final_B_pasteback', 'weights_on', 'actual_E_site_traces')


def policy():
    refs = {}
    for name, relative, digest in (
        ('original_terminal', 'clfa_direction_v1/editB_refA_LP003_run001/terminal_report.json',
         '167ef68e6e890bddaf56a39f501922fce9d74b33ee2a4015e5bdec487a89c5ef'),
        ('original_audit', 'clfa_direction_v1/editB_refA_LP003_run001/inference_audit.json',
         'a33d3ab251b96b32cc0f00fccb0d1699edd8edca571e9ffbda678f5158feb070'),
        ('original_output', 'clfa_direction_v1/editB_refA_LP003_run001/images/B.png',
         '2752104e511c28a7c938ec0f46e781fcf2ad0f16d3724ab6ce213bd5e8b8c59c'),
        ('original_mask', 'clfa_direction_v1/editB_refA_LP003_run001/editable_B_mask.png',
         'eb638333ab5cff8e376559e5b6a48a16328848d3d439e393e84aefae988c06c2'),
        ('trace_reference', 'clfa_direction_sft_v1/native_protocol_real_preflight001/native_G0_exact_replay_audit.json',
         '09e53399f4bc573373f2115833b373aee29891a0fac3fde49cde092bdb6b7601'),
        ('trace_reference_failed_terminal', 'clfa_direction_sft_v1/native_protocol_real_preflight001/terminal_report.json',
         'c0e2f8042a33cd8aead57830c2c5346a75b73288aed3d1d782a600065a5c628b')):
        ref = binding(ROOT / 'outputs/course' / relative)
        require(ref['sha256'] == digest, 'Retained native reproduction reference changed: ' + name)
        refs[name] = ref
    return dict(schema='clfa_direction_native_reproduction_policy_v2', **refs,
        RGB_units='8bit integer channel values', max_abs_limit=1, mean_abs_limit=.001,
        exact_trace_fields=list(TRACE_FIELDS), original_native_noise_logs_available=False,
        trace_reference_is_failed001=True, original_native_byte_equality_required=False,
        rationale='Frozen FaRL CUDA resize gradients may be nondeterministic; preserve actual byte and pixel differences')


def compare_traces(actual, reference):
    require(actual.get('schema') == reference.get('schema') == 'clfa_direction_actual_sampling_v1',
        'Actual audited sampling traces required')
    require(all(key in actual and key in reference for key in TRACE_FIELDS), 'Missing native trace field')
    require(actual['UNet_calls'] == len(actual['timesteps']) == len(actual['step_noise_sha256']) == 46
        and len(actual['FaRL_gradient_norms']) == 46 and actual['FaRL_on'] is True
        and actual['weights_on'] is False and actual['E_applied_to_uc_and_c'] is False,
        'Zero-update original-settings46-step FaRL replay required')
    mismatches = [key for key in TRACE_FIELDS if actual[key] != reference[key]]
    require(not mismatches, 'Native trace differs from retained failed001: ' + ','.join(mismatches))
    return dict(exact_to_failed001=True, fields=list(TRACE_FIELDS), mismatch_fields=[])


def compare_rgb(original_path, output_path):
    import numpy as np
    from PIL import Image
    arrays = []
    for path in (original_path, output_path):
        with Image.open(path) as image:
            require(image.mode == 'RGB' and image.size == (512, 512), 'Actual RGB512 native outputs required')
            arrays.append(np.asarray(image).astype(np.int16))
    difference = arrays[1] - arrays[0]; absolute = np.abs(difference)
    return dict(shape=[512, 512, 3], channel_count=int(difference.size),
        changed_channels=int(np.count_nonzero(difference)),
        changed_pixels=int(np.count_nonzero(np.any(difference != 0, axis=2))),
        negative_channels=int(np.count_nonzero(difference < 0)),
        positive_channels=int(np.count_nonzero(difference > 0)),
        max_abs=int(absolute.max()), mean_abs=float(absolute.mean()),
        sum_abs=int(absolute.sum()), pixels_equal=bool(not np.any(difference)),
        same_file_bytes=Path(original_path).read_bytes() == Path(output_path).read_bytes())


def compare(output, audit, mask, declared_policy):
    import numpy as np
    from PIL import Image
    require(declared_policy == policy(), 'Frozen numerical reproduction policy changed')
    for ref in (output, audit, mask):
        require(sha(ref['path']) == ref['sha256'], 'Actual replay artifact bytes changed')
    original = read_bound(declared_policy['original_terminal'])
    failed = read_bound(declared_policy['trace_reference_failed_terminal'])
    require(original.get('completed') is True and failed.get('completed') is False
        and failed.get('mode') == 'preflight' and failed.get('actual_updates') == 0
        and failed.get('microsteps') == 0, 'Original success and retained001 failure required')
    actual = read_bound(audit); reference = read_bound(declared_policy['trace_reference'])
    trace = compare_traces(actual, reference)
    roles = read_bound(declared_policy['original_audit'])['expected_input_tensors']
    require(all(actual[key] == value for key, value in roles.items()), 'Original A/B tensor roles differ')
    with Image.open(mask['path']) as current, Image.open(declared_policy['original_mask']['path']) as old:
        require(current.mode == old.mode == 'L' and current.size == old.size == (512, 512)
            and np.array_equal(np.asarray(current), np.asarray(old)), 'Original B mask pixels differ')
    difference = compare_rgb(declared_policy['original_output']['path'], output['path'])
    within = difference['max_abs'] <= declared_policy['max_abs_limit'] and difference['mean_abs'] <= declared_policy['mean_abs_limit']
    return dict(schema='clfa_direction_native_numerical_comparison_v2', output=output, audit=audit, mask=mask,
        policy=declared_policy, trace_comparison=trace, original_roles_exact=True, original_mask_pixels_exact=True,
        difference=difference, numerically_equivalent_to_original=within,
        original_native_noise_logs_available=False, exact_trace_reference='retained_failed_preflight001')
