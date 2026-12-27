"""One finite TRAIN-only intervention probe; inspection is CPU-only by default.

This separate entry never calls or patches Runtime.sample. It reuses the same
loaded checkpoint and original B conditioning, but splits the two inner flags.
Only an explicit root --execute may instantiate a network or use GPU0.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new, sha

NAMESPACE = ROOT / 'outputs/course/clfa_direction_sft_v1'
PLAN_SCHEMA = 'clfa_direction_branch_probe001_plan_v1'
TERMINAL_SCHEMA = 'clfa_direction_branch_probe001_terminal_v1'
AUDIT_SCHEMA = 'clfa_direction_branch_probe001_actual_sampling_v1'
FIXED_IDS = ('LP32_003', 'LP32_005')
CONTROLS = (('E_only', True, False), ('LoRA_only', False, True))
WRAPPERS = 128
PAIR_FIELDS = ('seed', 'FaRL_on', 'B_concat_sha256', 'B_latent_sha256', 'mask_sha256',
    'empty_text_sha256', 'source_B_tensor_sha256', 'target_A_tensor_sha256',
    'initial_noise_sha256', 'initial_latent_sha256', 'step_noise_sha256', 'timesteps',
    'CFG', 'eta', 'hard_sampler_projection', 'final_B_pasteback')
REFS = {
    'training_plan': ('native_protocol_LP66_train_plan001/plan.json',
        '5477e5c1c1165c2eba4199b8fa4e3b684572423942a7a4e905f202b5bc56898a'),
    'training_terminal': ('native_protocol_LP66_finite_SFT001/terminal_report.json',
        '777af14b15214b635c8b70be6833f262b533575a12e1b27afc6b383d11fd95af'),
    'checkpoint': ('native_protocol_LP66_finite_SFT001/final.pt',
        'f5f7b3a66d1ce29857e00ec56b25412188c17ab8bb5b90542f80cc2397cdc42a'),
    'sanity_protocol': ('LP66_sanity4_evaluation_protocol001/plan.json',
        '5176f255d013cc0399095f6e22b9324990b57e5aa08b90224311c0a197122992'),
    'sanity_terminal': ('LP66_sanity4_paired_run001/terminal_report.json',
        '5bdf572751edf1008926554691fae6e703fa56b76eb3a76b522a8ab9fe5d99ed'),
    'input_snapshot': ('LP66_branch_failure_CPU_diagnostic001/static_bindings_and_probe_inputs.json',
        '093e116f304a7e446462fb118260c5cf5550d9ef30bbf4721979056511853496'),
}


def checked(reference):
    require(isinstance(reference, dict) and Path(reference['path']).is_absolute()
        and Path(reference['path']).is_relative_to(ROOT)
        and sha(reference['path']) == reference['sha256'], 'Absolute unchanged project artifact required')
    return reference


def cpu_tensor_sha(value):
    import hashlib, torch
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
        + value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def expected_plan():
    refs = {name: checked(dict(path=str(NAMESPACE / rel), sha256=digest))
            for name, (rel, digest) in REFS.items()}
    training = read_bound(refs['training_plan']); terminal = read_bound(refs['training_terminal'])
    protocol = read_bound(refs['sanity_protocol']); previous = read_bound(refs['sanity_terminal'])
    snapshot = read_bound(refs['input_snapshot'])
    sidecar_ref = checked(binding(str(refs['checkpoint']['path']) + '.json'))
    sidecar = read_bound(sidecar_ref)
    require(sidecar['checkpoint'] == refs['checkpoint'] and sidecar['actual_updates'] == 256
        and sidecar['microsteps'] == 1024 and len(sidecar['trainable_hashes']) == 266
        and sidecar['final_checkpoint_eligible'] is True, 'Actual final266 hash sidecar required')
    require(terminal['completed'] is True and terminal['actual_updates'] == 256
        and terminal['microsteps'] == 1024 and terminal['final_checkpoint'] == refs['checkpoint']
        and terminal['trial_plan'] == refs['training_plan'], 'Actual completed final training required')
    require(previous['completed'] is True and previous['protocol'] == refs['sanity_protocol']
        and previous['checkpoint'] == refs['checkpoint'] and len(previous['records']) == 8
        and previous['actual_new_samples'] == 12 and previous['actual_sampling_UNet_calls'] == 552,
        'Actual fixed completed sanity baseline required')
    old_code = {name: checked(ref) for name, ref in protocol['code'].items()}
    require(all(old_code[name] == ref for name, ref in training['code'].items())
        and all(old_code[name] == ref for name, ref in snapshot['source_bindings'].items()),
        'Do not change any frozen old source')
    records = []
    require([r['candidate_id'] for r in protocol['records'][:2]] == list(FIXED_IDS)
        and [r['candidate_id'] for r in snapshot['inputs']] == list(FIXED_IDS), 'Fixed first two TRAIN sources only')
    for old in snapshot['inputs']:
        source = next(r for r in protocol['records'] if r['candidate_id'] == old['candidate_id'])
        pair = next(r for r in previous['records'] if r['candidate_id'] == old['candidate_id']
            and r['arm'] == 'course_E_only')
        require(source['split'] == old['split'] == 'train' and source['sample_id'] == old['sample_id']
            and pair['paired'] is True, 'Only these paired TRAIN inputs may be used')
        row = dict(old)
        for name in ('A_display_only', 'B', 'frozen_E', 'Xprime_display_only',
                     'prepared_B_receipt', 'prepared_B_conditioning'):
            checked(row[name])
        Bmeta = read_bound(row['prepared_B_receipt'])
        require(Bmeta['condition'] == row['prepared_B_conditioning'] and Bmeta['B_input'] == source['B']
            and row['frozen_E'] == source['motion_only'], 'Reuse exact existing B and E artifacts')
        for label, role in (('reuse_G0', 'G0'), ('reuse_full_G1', 'G1')):
            checked(row[label]['output']); actual = read_bound(checked(row[label]['receipt']))
            require(actual['status'] == 'generated' and actual['output'] == row[label]['output']
                and actual == {k: v for k, v in pair[role].items() if k != 'receipt'},
                'Exact existing baseline receipt required')
        G0 = pair['G0']['audit']; full = pair['G1']['audit']
        require(all(G0[key] == full[key] for key in PAIR_FIELDS)
            and full['FaRL_on'] is False and full['UNet_calls'] == 46
            and full['E_sha256'] == read_bound(row['full_G1_trace_reference'])['audit']['E_sha256'],
            'Original same-input course G0/full G1 trace required')
        row['expected_pair_trace'] = {key: full[key] for key in PAIR_FIELDS}
        row['expected_E_sha256'] = full['E_sha256']
        import torch
        Bpayload = torch.load(row['prepared_B_conditioning']['path'], map_location='cpu', weights_only=True)
        require(set(Bpayload['rng_after_Blatent']) == {'cpu', 'cuda'}, 'Original CPU/CUDA RNG payload required')
        row['expected_B_rng_sha256'] = {k: cpu_tensor_sha(v) for k, v in Bpayload['rng_after_Blatent'].items()}
        records.append(row)
    extra = 'third_party/Face-Anonymization/ldm/models/diffusion/ddim.py'
    return dict(schema=PLAN_SCHEMA, frozen=True, **refs, old_code=old_code,
        checkpoint_tensor_sidecar=sidecar_ref, checkpoint_trainable_hashes=sidecar['trainable_hashes'],
        code={str(Path(__file__).relative_to(ROOT)).replace('\\', '/'): binding(__file__),
              extra: binding(ROOT / extra)}, records=records, normalizer=training['normalization'],
        source_order=list(FIXED_IDS), arm='course_E_only',
        controls=[dict(name=name, E_on=e, native_LoRA_on=l) for name, e, l in CONTROLS],
        budget=dict(TRAIN_sources=2, new_images=4,
            sampling_UNet_calls=184, extra_prediction_calls=0, extra_baseline_images=0,
            optimizer_updates=0, fresh_E_extractions=0, teacher_VAE_encodings=0),
        expected_native_wrapper_count=WRAPPERS, expected_trainable_tensors=266,
        sampling=dict(seed=0, requested_steps=45, actual_steps=46, CFG=0., eta=1.,
            empty_text=True, FaRL=False, A_RGB_to_G=False, hard_projection=False, final_pasteback=False,
            B_preparation='load exact previous conditioning.pt including CPU/CUDA RNG; no VAE/parser forward'),
        reuse_G0_and_full_G1_only=True, replace_failures=False, automatic_followup=False,
        val_or_test_used=False, numerical_scores=False, quality_improvement_claimed=False,
        interpretation='Interventions on one joint checkpoint; E QKV also traverse native LoRA. No unique causal attribution.')


def validate_plan(reference):
    plan = read_bound(checked(reference))
    require(plan == expected_plan(), 'Frozen branch-probe code/input/budget plan changed')
    return plan


def inventory(runtime, named):
    from course.diffusion_sft_v1.lora import adapters
    wrappers = runtime.e_branch.native_lora
    require(len(wrappers) == WRAPPERS
        and {id(v) for v in wrappers.values()} == {id(v) for v in adapters(runtime.model).values()}
        and len(named) == 266
        and {name for name in named if name.startswith('lora_native.')} == {
            'lora_native.' + path + '.' + part for path in wrappers for part in ('A', 'B')},
        'Actual exact128 wrappers /256 native LoRA tensors required')
    return dict(sorted(wrappers.items()))


def callable_identity(value):
    return (getattr(value, '__func__', value), getattr(value, '__self__', None))


def callable_description(value):
    function, owner = callable_identity(value)
    return dict(module=getattr(function, '__module__', None), qualname=getattr(function, '__qualname__', None),
        function_id=id(function), owner_id=id(owner) if owner is not None else None)


class Observer:
    """Hooks observe actual execution; no neural forward is performed here."""
    def __init__(self, runtime, wrappers, e_on, lora_on, audit):
        self.runtime, self.wrappers = runtime, wrappers
        self.e_on, self.lora_on, self.audit = e_on, lora_on, audit
        self.handles = []; self.current = None

    def install(self):
        unet = self.runtime.model.model.diffusion_model
        self.handles.append(unet.register_forward_pre_hook(self.before, with_kwargs=True))
        self.handles.append(unet.register_forward_hook(self.after))
        for name, module in self.wrappers.items():
            def hit(mod, args, key=name):
                require(self.current is not None, 'Wrapper executed outside observed UNet')
                enabled = bool(mod.enabled)
                item = self.current['wrapper_hits'].setdefault(key, dict(calls=0, enabled_true=0, enabled_false=0))
                item['calls'] += 1; item['enabled_true' if enabled else 'enabled_false'] += 1
                require(enabled is self.lora_on and not self.runtime.torch.is_grad_enabled(),
                    'Actual wrapper flag/grad state differs')
            self.handles.append(module.register_forward_pre_hook(hit))
        for site, branch in self.runtime.e_branch.sites.items():
            def e_hit(mod, args, key=site):
                require(self.current is not None, 'E residual executed outside observed UNet')
                self.current['E_terminal_hits'][key] += 1
                require(self.e_on, 'Disabled E residual actually executed')
            self.handles.append(branch.lowrank_B.register_forward_pre_hook(e_hit))

    def before(self, module, args, kwargs):
        require(self.current is None and self.runtime.sampling, 'Overlapping/outside UNet observation')
        timestep = kwargs.get('timesteps', args[1] if len(args) > 1 else None)
        require(timestep is not None and tuple(timestep.shape) == (2,)
            and bool((timestep == timestep[0]).all()), 'Actual two timestep rows required')
        flags = {name: bool(mod.enabled) for name, mod in self.wrappers.items()}
        row = dict(ordinal=len(self.audit['UNet_observations']), timestep=int(timestep[0]),
            input_shape=list(args[0].shape), actual_native_LoRA_flags=flags,
            wrapper_hits={}, E_terminal_hits=dict(middle=0, last64=0),
            grad_enabled=self.runtime.torch.is_grad_enabled(), returned=False)
        self.audit['UNet_observations'].append(row); self.current = row
        require(len(flags) == WRAPPERS and all(v is self.lora_on for v in flags.values())
            and row['input_shape'] == [2, 9, 64, 64] and row['grad_enabled'] is False,
            'Actual wrapper inventory/flag/two-row input differs')

    def after(self, module, args, result):
        require(self.current is not None, 'Missing UNet entry observation')
        self.current['returned'] = True; self.current = None

    def close(self):
        errors = []
        for handle in reversed(self.handles):
            try: handle.remove()
            except BaseException as error: errors.append(type(error).__name__ + ': ' + str(error))
        self.handles = []
        return errors


def restoration(runtime, named, wrappers, expected_hashes, before_flags, before_forwards, hook_errors):
    from .runtime import tensor_sha
    result = dict(hook_removal_errors=hook_errors, flags={n: bool(m.enabled) for n, m in wrappers.items()},
        E_bound={n: bool(s._bound) for n, s in runtime.e_branch.sites.items()},
        E_forward_descriptions={n: callable_description(s._block.forward) for n, s in runtime.e_branch.sites.items()},
        forwards_restored={n: callable_identity(s._block.forward) == before_forwards[n]
                          for n, s in runtime.e_branch.sites.items()}, errors=[])
    try:
        result['trainable_hashes'] = {n: tensor_sha(p) for n, p in named.items()}
        result['all266_exact_to_final'] = result['trainable_hashes'] == expected_hashes
        result['all_gradients_None'] = all(p.grad is None for p in runtime.model.parameters())
        runtime.check_frozen(); result['frozen_base_E_parser'] = True
    except BaseException as error:
        result['errors'].append(type(error).__name__ + ': ' + str(error))
    result['valid'] = bool(not hook_errors and not result['errors']
        and result['flags'] == before_flags and not any(result['E_bound'].values())
        and all(result['forwards_restored'].values()) and result.get('all266_exact_to_final')
        and result.get('all_gradients_None') and result.get('frozen_base_E_parser'))
    return result


def sample_split(runtime, prepared_B, E63, *, e_on, lora_on, named, expected_hashes, holder):
    """Original audited sampling sequence with two separate inner contexts."""
    from course.diffusion_sft_v1.lora import enabled
    from .runtime import tensor_sha
    torch = runtime.torch; wrappers = inventory(runtime, named)
    require(type(e_on) is bool and type(lora_on) is bool and e_on != lora_on
        and not runtime.sampling, 'Only the two declared mixed controls may sample')
    E = E63.to(runtime.empty.device).detach()
    require(E.shape == (1, 63) and bool(E.isfinite().all()), 'Exact detached E63 required')
    before_flags = {n: bool(m.enabled) for n, m in wrappers.items()}
    before_forwards = {n: callable_identity(s._block.forward) for n, s in runtime.e_branch.sites.items()}
    require(all(before_flags.values()) and not any(s._bound for s in runtime.e_branch.sites.values())
        and {n: tensor_sha(p) for n, p in named.items()} == expected_hashes,
        'Unbound exact same266 checkpoint required before each sample')
    audit = dict(schema=AUDIT_SCHEMA, seed=0, FaRL_on=False, A_RGB_reads=0,
        A_RGB_to_UNet=False, A_VAE_encodes=0, requested_E_enabled=e_on,
        requested_native_LoRA_enabled=lora_on, E_sha256=tensor_sha(E),
        E_row_sha256=[tensor_sha(E)] * 2, E_applied_to_uc_and_c=e_on,
        B_concat_sha256=tensor_sha(prepared_B['B_concat']), B_latent_sha256=tensor_sha(prepared_B['B_latent']),
        mask_sha256=tensor_sha(prepared_B['mask']), empty_text_sha256=tensor_sha(runtime.empty),
        source_B_tensor_sha256=tensor_sha(prepared_B['B']), target_A_tensor_sha256=None,
        original_B_conditioning=prepared_B['original_conditioning'],
        RNG_after_Blatent_sha256={k: tensor_sha(v) for k, v in prepared_B['rng_after_Blatent'].items()},
        step_noise_sha256=[], timesteps=[], UNet_calls=0, UNet_observations=[],
        FaRL_gradient_norms=[], zero_correction_calls=0, actual_E_site_traces=[],
        CFG=0., eta=1., hard_sampler_projection=False, final_B_pasteback=False,
        native_wrapper_names=list(wrappers), optimizer_created=False, optimizer_updates=0)
    audit.update(before_native_LoRA_flags=before_flags,
        before_E_bound={n: bool(s._bound) for n, s in runtime.e_branch.sites.items()},
        before_E_forward_descriptions={n: callable_description(s._block.forward) for n, s in runtime.e_branch.sites.items()},
        checkpoint_trainable_hashes=expected_hashes)
    runtime.sample_audit = audit; holder['audit'] = audit; traces = []
    observer = Observer(runtime, wrappers, e_on, lora_on, audit)
    try:
        with runtime.guard.work('branch_probe_' + ('E_only' if e_on else 'LoRA_only')), torch.no_grad():
            torch.set_rng_state(prepared_B['rng_after_Blatent']['cpu'])
            torch.cuda.set_rng_state(prepared_B['rng_after_Blatent']['cuda'], 0)
            latent_B = prepared_B['B_latent'].to(runtime.empty.device)
            with torch.random.fork_rng(devices=[0]): initial_noise = torch.randn_like(latent_B)
            initial = runtime.model.q_sample(latent_B, torch.tensor([999], device=runtime.empty.device))
            audit.update(initial_noise_sha256=tensor_sha(initial_noise), initial_latent_sha256=tensor_sha(initial))
            condition = runtime.condition(prepared_B); B = prepared_B['B'].to(runtime.empty.device)
            observer.install(); runtime.sampling = True
            with enabled(runtime.model, lora_on), runtime.e_branch.bind(E.repeat(2, 1), enabled=e_on, trace=traces):
                latent, _ = runtime.sampler.sample(45, 1, [4, 64, 64], condition, verbose=False,
                    eta=1., unconditional_guidance_scale=0., unconditional_conditioning=condition,
                    x_T=initial, _t=1000, log_every_t=1, image=B, target_image=None,
                    sim_weight=0., dissim_weight=0., optim_weight=0.)
            holder['output_tensor'] = runtime.model.decode_first_stage(latent).clamp(-1, 1).detach().cpu()
    finally:
        active_error = sys.exc_info()[0] is not None
        runtime.sampling = False; audit['actual_E_site_traces'] = traces
        audit['restoration'] = restoration(runtime, named, wrappers, expected_hashes,
            before_flags, before_forwards, observer.close())
        if not audit['restoration']['valid'] and not active_error:
            raise ValueError('Actual branch/parameter/gradient/frozen restoration failed')
    require('output_tensor' in holder and bool(holder['output_tensor'].isfinite().all()),
        'Actual finite decoded tensor required')
    return audit


def validate_sampling(audit, row, e_on, lora_on):
    require(audit.get('schema') == AUDIT_SCHEMA
        and audit['requested_E_enabled'] is e_on and audit['requested_native_LoRA_enabled'] is lora_on
        and audit['E_applied_to_uc_and_c'] is e_on and audit['E_sha256'] == row['expected_E_sha256']
        and audit['E_row_sha256'] == [audit['E_sha256']] * 2
        and audit['original_B_conditioning'] == row['prepared_B_conditioning']
        and audit['RNG_after_Blatent_sha256'] == row['expected_B_rng_sha256']
        and all(audit[key] == row['expected_pair_trace'][key] for key in PAIR_FIELDS),
        'Actual split flags/E/initial/noise/B/text/reference trace differs from original pair')
    require(audit['UNet_calls'] == len(audit['timesteps']) == len(audit['step_noise_sha256'])
        == len(audit['UNet_observations']) == 46 and audit['zero_correction_calls'] == 46
        and not audit['FaRL_gradient_norms'] and audit['A_RGB_reads'] == audit['A_VAE_encodes'] == 0
        and audit['A_RGB_to_UNet'] is False and audit['optimizer_created'] is False
        and audit['optimizer_updates'] == 0 and audit['restoration']['valid'] is True,
        'Only exact46 course sampling with complete restoration is valid')
    names = audit['native_wrapper_names']; require(len(names) == len(set(names)) == WRAPPERS,
        'Exact128 distinct actually installed wrappers required')
    restored = audit['restoration']
    require(set(audit['before_native_LoRA_flags']) == set(names)
        and all(v is True for v in audit['before_native_LoRA_flags'].values())
        and restored['flags'] == audit['before_native_LoRA_flags']
        and audit['before_E_bound'] == restored['E_bound'] == dict(middle=False, last64=False)
        and restored['forwards_restored'] == dict(middle=True, last64=True)
        and restored['E_forward_descriptions'] == audit['before_E_forward_descriptions']
        and len(audit['checkpoint_trainable_hashes']) == 266
        and restored['trainable_hashes'] == audit['checkpoint_trainable_hashes']
        and restored['all266_exact_to_final'] is True and restored['all_gradients_None'] is True
        and restored['frozen_base_E_parser'] is True
        and not restored['hook_removal_errors'] and not restored['errors'],
        'Independently auditable flag/forward/266-hash/frozen restoration required')
    for i, observed in enumerate(audit['UNet_observations']):
        require(observed['ordinal'] == i and observed['timestep'] == audit['timesteps'][i]
            and observed['input_shape'] == [2, 9, 64, 64] and observed['grad_enabled'] is False
            and observed['returned'] is True and set(observed['actual_native_LoRA_flags']) == set(names)
            and all(v is lora_on for v in observed['actual_native_LoRA_flags'].values())
            and set(observed['wrapper_hits']) == set(names), 'Actual per-UNet wrapper execution differs')
        require(all(h['calls'] > 0 and h['enabled_true' if lora_on else 'enabled_false'] == h['calls']
            and h['enabled_false' if lora_on else 'enabled_true'] == 0
            for h in observed['wrapper_hits'].values())
            and observed['E_terminal_hits'] == dict(middle=int(e_on), last64=int(e_on)),
            'Actual executed wrapper or E residual flags differ')
    traces = audit['actual_E_site_traces']
    require(len(traces) == (92 if e_on else 0), 'Actual E trace count differs')
    for site in ('middle', 'last64'):
        values = [t for t in traces if t['site'] == site]
        require([t['site_ordinal'] for t in values] == (list(range(46)) if e_on else [])
            and all(t['actual_captured_E_row_sha256'] == [audit['E_sha256']] * 2
                and t['E_shape'] == [2, 63] and t['explicit_checkpoint_E'] is True
                and t['query_shape'] == ([2, 64, 1280] if site == 'middle' else [2, 4096, 320])
                and t['text_shape'] == [2, 77, 1024] and t['actual_E_rows_identical'] is True for t in values),
            'Actual explicit two-row site E trace differs')
    return True


def load_B(runtime, row):
    from .runtime import tensor_sha
    ref = checked(row['prepared_B_conditioning'])
    result = runtime.torch.load(ref['path'], map_location='cpu', weights_only=True)
    shapes = dict(B=(1, 3, 512, 512), B_concat=(1, 5, 64, 64), B_latent=(1, 4, 64, 64), mask=(1, 1, 512, 512))
    require(set(result) == set(shapes) | {'rng_after_Blatent'}
        and all(tuple(result[k].shape) == shape and result[k].dtype == runtime.torch.float32
            and result[k].device.type == 'cpu' and bool(result[k].isfinite().all()) for k, shape in shapes.items())
        and set(result['rng_after_Blatent']) == {'cpu', 'cuda'}
        and all(v.dtype == runtime.torch.uint8 and v.ndim == 1 and v.device.type == 'cpu'
                for v in result['rng_after_Blatent'].values()), 'Exact finite cached B tensors/RNG required')
    trace = row['expected_pair_trace']
    require(all(tensor_sha(result[k]) == trace[field] for k, field in (
        ('B', 'source_B_tensor_sha256'), ('B_concat', 'B_concat_sha256'),
        ('B_latent', 'B_latent_sha256'), ('mask', 'mask_sha256'))), 'Cached B trace differs')
    result['original_conditioning'] = ref
    return result


def save_actual_output(holder, directory):
    value = holder.get('output_tensor')
    if value is None: return {}
    if bool(value.isfinite().all()):
        from torchvision.utils import save_image
        path = directory / 'C.png'; require(not path.exists(), 'Never overwrite a generated image')
        save_image((value[0] + 1) / 2, path)
        return dict(output=binding(path))
    import torch
    path = directory / 'nonfinite_raw_output.pt'; torch.save(value, path)
    return dict(nonfinite_raw_output=binding(path))


def close_slot(report, slot, holder, directory, plan_ref, delta):
    """Account spent calls before writes; write failure is a retained failure."""
    slot['actual_sampling_UNet_calls'] = delta
    report['actual_sampling_UNet_calls'] += delta
    try:
        if 'audit' in holder:
            save_new(directory / 'sampling_audit.json', holder['audit'])
            slot['audit'] = binding(directory / 'sampling_audit.json')
        save_new(directory / 'receipt.json', {**slot, 'plan': plan_ref})
        slot['receipt'] = binding(directory / 'receipt.json')
    except BaseException as error:
        message = type(error).__name__ + ': ' + str(error)
        slot.update(status='failed', artifact_write_error=message, artifact_write_traceback=traceback.format_exc())
        slot.setdefault('error', message)
        raise


def execute(plan_ref, out):
    plan = validate_plan(plan_ref)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
        'Only explicit root GPU0/original resource environment may execute')
    out = Path(out).resolve(); require(out.parent == NAMESPACE.resolve(), 'Exclusive new probe namespace required')
    out.mkdir(exist_ok=False)
    slots = [dict(candidate_id=row['candidate_id'], sample_id=row['sample_id'], control=name,
        E_on=e, native_LoRA_on=l, status='unattempted', actual_sampling_UNet_calls=0)
        for row in plan['records'] for name, e, l in CONTROLS]
    report = dict(schema=TERMINAL_SCHEMA, plan=plan_ref, producer_pid=os.getpid(), completed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), records=slots,
        actual_sampling_UNet_calls=0, actual_non_sampling_UNet_calls=0, actual_new_images=0,
        optimizer_created=False, optimizer_updates=0, fresh_E_extractions=0, teacher_VAE_encodings=0,
        B_VAE_encodings=0, new_baseline_images=0, models_load_attempted=False, models_loaded=False,
        GPU_execution_attempted=False, metrics_computed=False, val_or_test_used=False,
        failures_replaced=False, quality_improvement_claimed=False)
    save_new(out / 'execution_plan.json', dict(report))
    runtime = None; started = time.monotonic()
    try:
        from .runtime import Runtime, tensor_sha
        from . import training
        old_plan = read_bound(plan['training_plan'])
        training.validate_completed_training(plan['training_terminal'], plan['checkpoint'], plan['training_plan'])
        report.update(models_load_attempted=True, GPU_execution_attempted=True)
        runtime = Runtime.__new__(Runtime)
        runtime.memory = runtime.clip_module = runtime.forward_hook = None
        Runtime.__init__(runtime, out / 'runtime', old_plan['assets'], load_farl=False)
        report['models_loaded'] = True
        named = training.install_trainables(runtime, plan['normalizer'])
        state = training.reload_checkpoint(runtime, named, plan['checkpoint'], plan['training_plan'])
        expected_hashes = {n: tensor_sha(v) for n, v in state['trainable_state'].items()}
        require(expected_hashes == plan['checkpoint_trainable_hashes'], 'Actual loaded266 hashes differ from final sidecar')
        wrappers = inventory(runtime, named)
        report['actual_native_wrapper_names'] = list(wrappers)
        report['checkpoint_trainable_hashes'] = expected_hashes
        require(runtime.unet_calls == 0, 'No reload/preparation/replay UNet calls are allowed')
        for row in plan['records']:
            report['current_candidate_id'] = row['candidate_id']
            prepared = load_B(runtime, row); E = runtime.prepare_E(row['frozen_E'])
            require(tensor_sha(E) == row['expected_E_sha256'], 'Bound current E differs')
            for name, e, l in CONTROLS:
                slot = next(s for s in slots if s['candidate_id'] == row['candidate_id'] and s['control'] == name)
                directory = out / row['candidate_id'] / name; directory.mkdir(parents=True)
                slot.update(status='attempted', checkpoint=plan['checkpoint'], frozen_E=row['frozen_E'],
                    prepared_B_conditioning=row['prepared_B_conditioning'])
                holder = {}; before = runtime.unet_calls
                try:
                    audit = sample_split(runtime, prepared, E, e_on=e, lora_on=l,
                        named=named, expected_hashes=expected_hashes, holder=holder)
                    slot.update(save_actual_output(holder, directory))
                    validate_sampling(audit, row, e, l)
                    slot.update(status='generated', trace_matched_to_original_G0_and_full_G1=True)
                except BaseException as error:
                    message = type(error).__name__ + ': ' + str(error)
                    slot.update(status='failed', error=message, primary_sampling_error=message, traceback=traceback.format_exc())
                    if 'output' not in slot and 'nonfinite_raw_output' not in slot:
                        try: slot.update(save_actual_output(holder, directory))
                        except BaseException as output_error: slot['raw_output_save_error'] = str(output_error)
                    raise
                finally:
                    delta = runtime.unet_calls - before
                    close_slot(report, slot, holder, directory, plan_ref, delta)
                print(json.dumps(dict(candidate_id=row['candidate_id'], control=name, status=slot['status'],
                    receipt=slot['receipt']), ensure_ascii=False), flush=True)
        report['actual_non_sampling_UNet_calls'] = runtime.unet_calls - report['actual_sampling_UNet_calls']
        require(report['actual_sampling_UNet_calls'] == runtime.unet_calls == 184,
            'Exactly four46-step samples and no other UNet calls are allowed')
        runtime.check_frozen()
        require({n: tensor_sha(p) for n, p in named.items()} == expected_hashes
            and all(p.grad is None for p in runtime.model.parameters()), 'Final exact checkpoint/no-grad required')
        report['final_same266_frozen_no_grad'] = True
        report['completed'] = all(s['status'] == 'generated' for s in slots)
    except BaseException as error:
        report.update(completed=False, error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if runtime is not None:
            if hasattr(runtime, 'unet_calls'):
                report['actual_total_UNet_calls'] = runtime.unet_calls
                report['actual_non_sampling_UNet_calls'] = runtime.unet_calls - report['actual_sampling_UNet_calls']
            try: runtime.close()
            except BaseException as error: report.update(completed=False, cleanup_error=type(error).__name__ + ': ' + str(error))
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
            actual_new_images=sum('output' in s for s in slots),
            generated_slots=sum(s['status'] == 'generated' for s in slots),
            failed_slots=sum(s['status'] == 'failed' for s in slots),
            unattempted_slots=sum(s['status'] == 'unattempted' for s in slots))
        save_new(out / 'terminal_report.json', report)
    return report


def audit_terminal(reference, plan_ref):
    plan = validate_plan(plan_ref); terminal = read_bound(checked(reference))
    require(terminal.get('schema') == TERMINAL_SCHEMA and terminal['plan'] == plan_ref
        and terminal['optimizer_created'] is False and terminal['optimizer_updates'] == 0
        and terminal['actual_non_sampling_UNet_calls'] == 0
        and 0 <= terminal['actual_sampling_UNet_calls'] <= 184, 'Actual bounded zero-update terminal required')
    expected = [(r['candidate_id'], name, e, l) for r in plan['records'] for name, e, l in CONTROLS]
    require([(s['candidate_id'], s['control'], s['E_on'], s['native_LoRA_on'])
             for s in terminal['records']] == expected, 'Retain exact four fixed slots including failures')
    for slot in terminal['records']:
        require(slot['status'] in ('generated', 'failed', 'unattempted'), 'Producer must close every attempted slot')
        if 'receipt' in slot:
            require(read_bound(checked(slot['receipt'])) == {k: v for k, v in slot.items() if k != 'receipt'} | {'plan': plan_ref},
                'Closed slot receipt differs')
        if 'output' in slot: checked(slot['output'])
        if 'nonfinite_raw_output' in slot: checked(slot['nonfinite_raw_output'])
        if slot['status'] == 'generated':
            row = next(r for r in plan['records'] if r['candidate_id'] == slot['candidate_id'])
            audit = read_bound(checked(slot['audit']))
            require(audit['checkpoint_trainable_hashes'] == plan['checkpoint_trainable_hashes'],
                'Actual probe must bind all266 exact final hashes')
            validate_sampling(audit, row, slot['E_on'], slot['native_LoRA_on'])
            require(slot.get('trace_matched_to_original_G0_and_full_G1') is True and 'output' in slot,
                'Generated success requires a real image and validated trace')
    require(sum(s['actual_sampling_UNet_calls'] for s in terminal['records']) == terminal['actual_sampling_UNet_calls'],
        'Actual partial sampling calls must be fully accounted')
    if terminal['completed']:
        require(all(s['status'] == 'generated' for s in terminal['records'])
            and terminal['actual_sampling_UNet_calls'] == terminal['actual_total_UNet_calls'] == 184
            and terminal.get('final_same266_frozen_no_grad') is True
            and not any(k in terminal for k in ('error', 'cleanup_error')), 'Completed probe must close all four successes')
    return dict(ledger_valid=True, completed=terminal['completed'], actual_new_images=terminal['actual_new_images'],
        actual_sampling_UNet_calls=terminal['actual_sampling_UNet_calls'], models_loaded=False, GPU_used=False, metrics_computed=False)


def publish(reference, plan_ref, out):
    from PIL import Image, ImageDraw
    from .publication import native, font
    plan = validate_plan(plan_ref); terminal = read_bound(reference); ledger = audit_terminal(reference, plan_ref)
    out = Path(out).resolve(); require(out.is_relative_to(ROOT / 'results/bcanvas_motion_v1'), 'New website namespace required')
    out.mkdir(parents=True, exist_ok=False); (out / 'assets').mkdir(); (out / 'panels').mkdir()
    import html, shutil
    copies = {}; originals = []; panels = []; sections = []
    def copy(ref, role, cid):
        if ref is None: return None
        checked(ref)
        if ref['sha256'] not in copies:
            name = 'img%03d.png' % len(copies); destination = out / 'assets' / name
            native(ref); shutil.copyfile(ref['path'], destination)
            copies[ref['sha256']] = dict(original=ref, copy=binding(destination), relative='assets/' + name, uses=[])
            originals.append(copies[ref['sha256']])
        copies[ref['sha256']]['uses'].append(dict(role=role, candidate_id=cid))
        return copies[ref['sha256']]['relative']
    for row in plan['records']:
        cid = row['candidate_id']; slots = {s['control']: s for s in terminal['records'] if s['candidate_id'] == cid}
        refs = [row['A_display_only'], row['B'], row['Xprime_display_only'], row['reuse_G0']['output'],
            slots['E_only'].get('output'), slots['LoRA_only'].get('output'), row['reuse_full_G1']['output']]
        labels = ['A: motion', 'B: appearance', 'Xprime: teacher', 'G0: reused actual',
                  'E-only: new intervention', 'LoRA-only: new intervention', 'Full G1: reused actual']
        panel = Image.new('RGB', (3584, 680), 'white'); draw = ImageDraw.Draw(panel); links = []
        for i, (ref, label) in enumerate(zip(refs, labels)):
            draw.text((512 * i + 8, 12), label, font=font(21), fill='black')
            relative = copy(ref, label, cid)
            if ref is not None:
                panel.paste(native(ref), (512 * i, 48))
                links.append('<a href="' + relative + '">' + html.escape(label) + ' native512</a>')
            else:
                draw.rectangle((512 * i, 48, 512 * i + 511, 559), fill='#ddd')
                draw.text((512 * i + 12, 255), 'No actual PNG / retained NA', font=font(20), fill='black')
        draw.text((12, 578), cid + ' | ' + ' / '.join(n + ': ' + slots[n]['status'] for n, _, _ in CONTROLS), font=font(24), fill='black')
        draw.text((12, 621), 'TRAIN-only checkpoint interventions; reused G0/full G1; zero updates; not generalization or causal proof', font=font(21), fill='black')
        path = out / 'panels' / (cid + '.png'); panel.save(path); panels.append(binding(path))
        errors = [slots[name].get('error') for name, _, _ in CONTROLS if slots[name].get('error')]
        sections.append('<section><h2>' + html.escape(cid + ' / ' + row['sample_id']) + '</h2><a href="panels/' + path.name
            + '"><img src="panels/' + path.name + '"></a><p>' + ' / '.join(links) + '</p><p>' + html.escape(str(errors)) + '</p></section>')
    page = '<!doctype html><meta charset="utf-8"><title>Branch intervention probe</title><style>body{font:18px Arial;margin:16px;background:#eee}section{background:white;padding:12px;margin:20px 0}img{width:100%;height:auto}</style><h1>A / B / Xprime / G0 / E-only / LoRA-only / full G1</h1><p>Only the two declared TRAIN inputs. G0 and full G1 are unchanged real previous outputs. E-only and LoRA-only are zero-update interventions on the same joint checkpoint. E QKV also depend on native LoRA. All failures and NA remain; no automatic quality conclusion or causal claim.</p>' + ''.join(sections)
    (out / 'index.html').write_text(page, encoding='utf8')
    save_new(out / 'publication.json', dict(schema='clfa_direction_branch_probe001_actual_publication_v1',
        terminal=reference, plan=plan_ref, ledger=ledger, originals=originals, panels=panels,
        original_image_resize_performed=False, GPU_used=False, metrics_computed=False, quality_improvement_claimed=False))
    return dict(publication=binding(out / 'publication.json'), index=binding(out / 'index.html'),
        unique_originals=len(originals), panels=len(panels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'audit-terminal', 'publish-terminal'):
        parser.add_argument('--' + name); parser.add_argument('--' + name + '-sha256')
    parser.add_argument('--freeze-plan-out'); parser.add_argument('--out'); parser.add_argument('--publication-out')
    parser.add_argument('--execute', action='store_true'); args = parser.parse_args()
    if not args.execute: os.environ['CUDA_VISIBLE_DEVICES'] = ''
    def ref(name):
        p = getattr(args, name.replace('-', '_')); digest = getattr(args, name.replace('-', '_') + '_sha256')
        require(p and digest and Path(p).is_absolute(), 'Explicit absolute path/SHA required: ' + name)
        return dict(path=str(Path(p).resolve()), sha256=digest)
    require(sum(bool(x) for x in (args.execute, args.freeze_plan_out, args.audit_terminal, args.publish_terminal)) <= 1,
        'Choose one explicit mode')
    if args.freeze_plan_out:
        require(Path(args.freeze_plan_out).is_absolute(), 'Explicit absolute plan output required')
        path = Path(args.freeze_plan_out).resolve(); require(path.parent == NAMESPACE.resolve(), 'New plan namespace required')
        path.mkdir(exist_ok=False); save_new(path / 'plan.json', expected_plan())
        print(json.dumps(dict(plan=binding(path / 'plan.json'), models_loaded=False, GPU_used=False), ensure_ascii=False)); return
    if not args.plan:
        require(not args.execute and not args.audit_terminal and not args.publish_terminal,
            'Actual execution/audit/publication requires an explicit frozen plan')
        plan = expected_plan()
        print(json.dumps(dict(valid=True, status='CPU_INSPECTION_ONLY', source_order=plan['source_order'],
            budget=plan['budget'], models_loaded=False, GPU_used=False, sampling_executed=False), ensure_ascii=False)); return
    plan_ref = ref('plan'); plan = validate_plan(plan_ref)
    if args.audit_terminal:
        print(json.dumps(audit_terminal(ref('audit-terminal'), plan_ref), ensure_ascii=False)); return
    if args.publish_terminal:
        require(args.publication_out and Path(args.publication_out).is_absolute(), 'New absolute publication output required')
        print(json.dumps(publish(ref('publish-terminal'), plan_ref, args.publication_out), ensure_ascii=False)); return
    if not args.execute:
        print(json.dumps(dict(valid=True, source_order=plan['source_order'], budget=plan['budget'],
            models_loaded=False, GPU_used=False, sampling_executed=False), ensure_ascii=False)); return
    require(args.out and Path(args.out).is_absolute(), 'Explicit absolute new run output required')
    report = execute(plan_ref, args.out)
    print(json.dumps(dict(completed=report['completed'], terminal=binding(Path(args.out) / 'terminal_report.json'),
        actual_new_images=report['actual_new_images'], actual_sampling_UNet_calls=report['actual_sampling_UNet_calls']), ensure_ascii=False))
    raise SystemExit(0 if report['completed'] else 1)


if __name__ == '__main__':
    main()
