"""Finite four-image E-to-native-text probe; CPU inspection is the default.

The actual root launcher alone may use --execute. No optimizer or learned
conditioning branch is installed. Historical samplers remain unchanged.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from .common import ROOT, NAMESPACE, BASE_SHA, binding, read_bound, require, save_new, sha

SAMPLES = ('train_18408', 'train_18061')
ARMS = ('empty', 'Ecaption')
SEED = 20261029
PROBE = dict(schema='bcanvas_native_text_four_image_probe_v1',
    sample_ids=list(SAMPLES), b_id='B00', seed=SEED, arms=list(ARMS), image_budget=4,
    G0_base_checkpoint_sha256=BASE_SHA, CFG=4., unconditional_text='',
    empty_control_positive_text='', requested_DDIM_steps=45, actual_DDIM_steps=46,
    eta=1., precision='FP32', external_attribute_guidance='off',
    B_context_mask_initial_latent='reuse exact frozen B00 conditioning',
    LoRA_loaded=False, learned_time_adapter_loaded=False,
    original_A_RGB_or_latent_to_G=False, optimizer_created=False,
    actual_training_updates=0, automatic_training=False, automatic_followup=False,
    caption_is_lossy_coarse_E_projection=True, complete_E63_transfer_claimed=False,
    training_sources_not_generalization=True, quality_improvement_claimed=False)


def probe_code():
    names = ('caption_native_probe.py', 'coarse_caption_traincalibrated.py',
             'runtime.py', 'common.py')
    result = {str(Path(__file__).with_name(n).relative_to(ROOT)): binding(Path(__file__).with_name(n)) for n in names}
    for name in ('course/ab_caption_probe_v1/conditions.py',
                 'course/diffusion_sft_v1/caption_conditions.py',
                 'course/official_ab_audit_v1/memory.py',
                 'third_party/Face-Anonymization/ldm/models/diffusion/ddim.py',
                 'third_party/Face-Anonymization/ldm/models/diffusion/ddpm.py'):
        result[name] = binding(ROOT / name)
    return result


def validate_captions(reference):
    import torch
    from .coarse_caption_traincalibrated import make_caption
    from .runtime import tensor_sha
    document = read_bound(reference)
    rows = document['records']
    require(len(rows) == 2 and tuple(r['sample_id'] for r in rows) == SAMPLES,
            'Keep the exact two preselected training sources')
    b_canvas = None
    for row in rows:
        prepared = read_bound(row['prepared']); a = read_bound(row['A_features'])
        require(a['sample_id'] == row['sample_id'] and prepared['A_features'] == row['A_features'],
                'Caption must bind the actual cached source extraction')
        require(sha(a['motion_only']['path']) == a['motion_only']['sha256'], 'Frozen E cache changed')
        state = torch.load(a['motion_only']['path'], map_location='cpu', weights_only=True)
        require(tensor_sha(state['E63']) == a['E63_sha256'] == prepared['A_motion_E63_sha256'], 'E63 cache differs')
        features = dict(expression=state['expression'][0].tolist(),
                        head_rotation_matrix=state['rotation'][0].flatten().tolist(),
                        geometry=state['geometry'][0].tolist())
        actual = make_caption(features, valid=True)
        require(actual == row['caption'], 'Frozen caption differs from the actual E-to-text function')
        require(row['B_canvas'] == prepared['B_canvas'], 'Caption source B receipt differs')
        b = read_bound(row['B_canvas'])
        require(b['b_id'] == 'B00' and (b_canvas is None or b_canvas == row['B_canvas']), 'One identical B00 required')
        b_canvas = row['B_canvas']
        for ref in (b['B_input'], b['mask'], b['condition']):
            require(sha(ref['path']) == ref['sha256'], 'Frozen B image/mask/context changed')
    return document, rows


def runtime_class(prompts):
    """Reuse original loading/schedule/noise; cache text before its first offload."""
    import torch
    from . import runtime as native
    from course.official_ab_audit_v1 import memory

    class CaptionRuntime(native.Runtime):
        def __init__(self, out, attributes_python):
            self.text_cache = {}; self.text_trace = []
            original_offload = memory.offload_text_encoder_after_conditioning

            def cache_then_offload(model, conditions):
                require(not self.text_cache, 'Text cache hook may run only once')
                require(len(conditions) == 1, 'Original empty text cache required')
                self.text_cache[''] = conditions[0]
                unique = list(dict.fromkeys(p for p in prompts if p))
                with torch.no_grad():
                    for prompt in unique:
                        self.text_cache[prompt] = model.cond_stage_model.encode([prompt]).detach()
                return original_offload(model, list(self.text_cache.values()))

            memory.offload_text_encoder_after_conditioning = cache_then_offload
            try:
                super().__init__(out, attributes_python)
            finally:
                memory.offload_text_encoder_after_conditioning = original_offload
            require(set(self.text_cache) == {'', *prompts}, 'Cache every frozen prompt, no others')
            require(all(not v.requires_grad and tuple(v.shape) == (1, 77, 1024)
                        and v.dtype == torch.float32 and v.device.type == 'cuda'
                        for v in self.text_cache.values()), 'Frozen FP32 OpenCLIP conditions required')
            save_new(self.out / 'caption_text_cache.json', dict(
                conditions=[dict(prompt=p, prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                                 embedding_sha256=native.tensor_sha(v), shape=list(v.shape))
                            for p, v in self.text_cache.items()],
                cached_before_first_text_encoder_offload=True,
                text_encoder_current_devices=sorted({str(p.device) for p in self.model.cond_stage_model.parameters()}),
                trainable_text_parameters=0, actual_training_updates=0))

        def condition_for(self, prepared, prompt):
            return dict(c_concat=[prepared['B_concat']], c_crossattn=[self.text_cache[prompt]])

        def sample(self, prepared, seed, guidance='off'):
            require(guidance == 'off' and seed == SEED, 'Exact fixed no-guidance control required')
            self.current = prepared; self.trace = []; self.text_trace = []; self.guidance_mode = 'off'
            self.seed(seed)
            prompt = prepared['positive_prompt']
            uc = self.condition_for(prepared, ''); c = self.condition_for(prepared, prompt)
            expected_context = torch.cat([self.text_cache[''], self.text_cache[prompt]], dim=0)
            expected_concat = torch.cat([prepared['B_concat'], prepared['B_concat']], dim=0)

            def observe_actual_UNet(module, args, kwargs):
                context = kwargs['context']; actual_input = args[0]; actual_t = args[1]
                require(tuple(context.shape) == (2, 77, 1024) and actual_input.shape[:2] == (2, 9),
                        'Native CFG batch2 hybrid UNet required')
                require(torch.equal(context, expected_context) and torch.equal(actual_input[:, 4:], expected_concat),
                        'Actual UNet text or B-only concat differs from cached [uc,c]')
                require(actual_t[0] == actual_t[1], 'CFG timestep mismatch')
                self.text_trace.append(dict(ordinal=len(self.text_trace), timestep=int(actual_t[0]),
                    actual_context_shape=list(context.shape), CFG_batch_order=['unconditional_empty', 'positive'],
                    unconditional_embedding_sha256=native.tensor_sha(context[:1]),
                    positive_embedding_sha256=native.tensor_sha(context[1:]),
                    actual_B_concat_matches_both_halves=True, actual_context_matches_cached=True))

            handle = self.model.model.diffusion_model.register_forward_pre_hook(observe_actual_UNet, with_kwargs=True)
            try:
                with torch.no_grad():
                    initial = self.model.q_sample(prepared['B_latent'], torch.tensor([999], device='cuda:0'))
                initial_sha = native.tensor_sha(initial)
                latent, _ = self.sampler.sample(45, 1, [4, 64, 64], c, verbose=False,
                    eta=1., unconditional_guidance_scale=4., unconditional_conditioning=uc,
                    x_T=initial, _t=1000, log_every_t=1,
                    image=prepared['B'], target_image=prepared['B'],
                    sim_weight=0., dissim_weight=0., optim_weight=0.)
                require(len(self.trace) == len(self.text_trace) == 46 and bool(torch.isfinite(latent).all()),
                        'Finite 46 native steps with actual text observations required')
                return latent, initial_sha, self.trace
            finally:
                handle.remove()
    return CaptionRuntime


def load_frozen_B(runtime, reference):
    import numpy as np
    from PIL import Image
    from .runtime import tensor_sha
    b = read_bound(reference); torch = runtime.torch
    require(sha(b['condition']['path']) == b['condition']['sha256'], 'B cache changed')
    state = torch.load(b['condition']['path'], map_location='cpu', weights_only=True)
    concat = state['B_concat'].cuda(); latent = state['B_latent'].cuda()
    require(tensor_sha(concat) == b['B_concat_sha256'] and tensor_sha(latent) == b['B_latent_sha256'], 'B tensor differs')
    with Image.open(b['mask']['path']) as image:
        mask = torch.from_numpy(np.asarray(image).copy()).float()[None, None].cuda() / 255.
    B = runtime.rgb(b['B_input']['path'])
    return dict(B=B, B_concat=concat, B_latent=latent, mask=mask, B_crop=b['B_own_crop'],
                latent_mask=torch.nn.functional.interpolate(mask, size=(64, 64)), B_receipt=reference)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captions', required=True); p.add_argument('--captions-sha256', required=True)
    p.add_argument('--plan'); p.add_argument('--plan-sha256'); p.add_argument('--freeze-plan-out')
    p.add_argument('--out'); p.add_argument('--execute', action='store_true')
    p.add_argument('--attributes-python', default=str(ROOT / '.envs/attributes/bin/python'))
    args = p.parse_args()
    if not args.execute: os.environ['CUDA_VISIBLE_DEVICES'] = ''
    caption_ref = dict(path=str(Path(args.captions).absolute()), sha256=args.captions_sha256)
    document, rows = validate_captions(caption_ref)
    plan = dict(protocol=PROBE, captions=caption_ref, code=probe_code(), frozen=True,
                actual_prompts=[dict(sample_id=r['sample_id'], prompt=r['caption']['prompt'],
                                    prompt_sha256=r['caption']['prompt_sha256']) for r in rows])
    if not args.execute:
        if args.freeze_plan_out:
            out = Path(args.freeze_plan_out).absolute()
            require(out.parent == NAMESPACE.absolute(), 'Exclusive direct child plan directory required')
            out.mkdir(exist_ok=False); save_new(out / 'plan.json', plan)
            plan = dict(plan=plan, frozen_plan=binding(out / 'plan.json'))
        print(json.dumps(dict(inspected=True, result=plan, GPU_used=False, models_loaded=False,
                              sampling_executed=False, actual_training_updates=0), ensure_ascii=False)); return
    require(args.plan and args.plan_sha256, 'Root must bind the exact frozen reviewed plan')
    plan_ref = dict(path=str(Path(args.plan).absolute()), sha256=args.plan_sha256)
    require(read_bound(plan_ref) == plan, 'Reviewed plan/captions/code changed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True', 'Root GPU0 environment required')
    out = Path(args.out).absolute(); require(out.parent == NAMESPACE.absolute(), 'Exclusive direct child output required')
    out.mkdir(exist_ok=False); save_new(out / 'execution_plan.json', dict(plan=plan_ref, **plan))
    report = dict(protocol=PROBE, plan=plan_ref, completed=False, started_utc=datetime.now(timezone.utc).isoformat(),
                  cases=[dict(sample_id=s, arm=a, status='unattempted') for s in SAMPLES for a in ARMS])
    runtime = None; started = time.monotonic()
    try:
        from PIL import Image
        import numpy as np
        from .runtime import tensor_sha
        Runtime = runtime_class([r['caption']['prompt'] for r in rows])
        (out / 'runtime').mkdir(); runtime = Runtime(out / 'runtime', Path(args.attributes_python))
        prepared_B = load_frozen_B(runtime, rows[0]['B_canvas'])
        for i, row in enumerate(rows):
            for j, arm in enumerate(ARMS):
                case = report['cases'][i * 2 + j]; case['status'] = 'attempted'
                directory = out / row['sample_id'] / arm; directory.mkdir(parents=True)
                prompt = '' if arm == 'empty' else row['caption']['prompt']
                save_new(directory / 'caption.json', dict(prompt=prompt, arm=arm, source_caption=row['caption'],
                                                          A_features=row['A_features'], B_canvas=row['B_canvas']))
                try:
                    with runtime.guard.work('native_text_' + row['sample_id'] + '_' + arm):
                        latent, initial_sha, trace = runtime.sample(dict(**prepared_B, positive_prompt=prompt), SEED, 'off')
                        with runtime.torch.no_grad():
                            image = (runtime.model.decode_first_stage(latent).clamp(-1, 1)[0] + 1) / 2
                            pixels = (image.permute(1, 2, 0).cpu().numpy() * 255 + .5).clip(0, 255).astype(np.uint8)
                        Image.fromarray(pixels).save(directory / 'C.png'); runtime.check_frozen()
                    save_new(directory / 'guidance.json', trace); save_new(directory / 'actual_UNet_text.json', runtime.text_trace)
                    case.update(status='generated', output=binding(directory / 'C.png'),
                        initial_latent_sha256=initial_sha, latent_sha256=tensor_sha(latent),
                        pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                        step_noise_sha256=[r['step_noise_sha256'] for r in trace], actual_steps=len(trace),
                        actual_UNet_text=binding(directory / 'actual_UNet_text.json'), caption=binding(directory / 'caption.json'))
                except BaseException as error:
                    case.update(status='failed', error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
                    if runtime.trace: save_new(directory / 'partial_guidance.json', runtime.trace)
                    if runtime.text_trace: save_new(directory / 'partial_actual_UNet_text.json', runtime.text_trace)
                    save_new(directory / 'receipt.json', case)
                    if isinstance(error, (KeyboardInterrupt, SystemExit)) or 'out of memory' in str(error).lower(): raise
                else:
                    save_new(directory / 'receipt.json', case)
                print(dict(sample_id=row['sample_id'], arm=arm, status=case['status']), flush=True)
        runtime.check_frozen(final=True)
        generated = [r for r in report['cases'] if r['status'] == 'generated']
        report['same_initial_latent_all_four'] = len(generated) == 4 and len({r['initial_latent_sha256'] for r in generated}) == 1
        report['same_step_noise_all_four'] = len(generated) == 4 and all(r['step_noise_sha256'] == generated[0]['step_noise_sha256'] for r in generated)
        report['empty_control_same_pixels_across_A'] = len(generated) == 4 and report['cases'][0]['pixel_sha256'] == report['cases'][2]['pixel_sha256']
        report['completed'] = len(generated) == 4 and report['same_initial_latent_all_four'] and report['same_step_noise_all_four'] and report['empty_control_same_pixels_across_A']
    except BaseException as error:
        report.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
        for case in report['cases']:
            if case['status'] == 'attempted': case.update(status='failed', error=report['error'])
    finally:
        if runtime is not None:
            try: runtime.close()
            except BaseException as error: report.update(completed=False, cleanup_error=str(error))
        report.update(generated=sum(r['status'] == 'generated' for r in report['cases']),
                      failed=sum(r['status'] == 'failed' for r in report['cases']),
                      unattempted=sum(r['status'] == 'unattempted' for r in report['cases']),
                      finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        save_new(out / 'terminal_report.json', report)
    print(json.dumps({k: report[k] for k in ('completed', 'generated', 'failed', 'unattempted')}, ensure_ascii=False))
    raise SystemExit(0 if report['completed'] else 1)


if __name__ == '__main__': main()
