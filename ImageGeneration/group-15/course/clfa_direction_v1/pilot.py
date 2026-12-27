"""One native CLFA pilot: edit B, reference the entire same prepared A512 as LP.

Default inspection is CPU-only. Only root may execute the one-image GPU pilot.
This is neither SFT nor proof of anonymous identity or motion transfer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import native_repo_baseline_v1_clfa as native

NAMESPACE = ROOT / 'outputs/course/clfa_direction_v1'
BASE_SHA = '2a208a7ded5d42dcb0c0ec908b23c631002091e06afe7e76d16cd11079f8d4e3'
ATTR_SHA = 'a6980a4b7fea7be91bd9982e5267e59d610cce6d9bd0a7102f62e36f73d7d772'
PLAN_SCHEMA = 'clfa_edit_B_reference_A_single_pilot_plan_v1'
TERMINAL_SCHEMA = 'clfa_edit_B_reference_A_single_pilot_terminal_v1'
sha, binding, save_new = native.sha, native.bind, native.write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bound(reference):
    require(sha(reference['path']) == reference['sha256'], 'Bound file bytes changed')
    return json.loads(Path(reference['path']).read_text(encoding='utf8'))


def output_scope(path):
    path = Path(path).resolve()
    require(path.parent == NAMESPACE.resolve(), 'Exclusive direct child of clfa_direction_v1 required')
    return path


def image_info(reference):
    from PIL import Image
    require(sha(reference['path']) == reference['sha256'], 'Input image bytes changed')
    with Image.open(reference['path']) as image:
        result = dict(size=list(image.size), mode=image.mode, format=image.format)
        image.verify()
    require(result == dict(size=[512, 512], mode='RGB', format='PNG'), 'Exact RGB512 PNG required')
    return result


def select_case(receipt_ref, source_B_ref, target_A_ref):
    receipt = read_bound(receipt_ref)
    require(receipt.get('schema') == 'bcanvas_LP_official_candidate_v1'
        and receipt.get('candidate_id') == 'LP32_003'
        and receipt.get('sample_id') == 'train_04334' and receipt.get('b_id') == 'B01'
        and receipt.get('status') == 'generated' and receipt.get('actual_training_updates') == 0
        and receipt.get('optimizer_created') is False, 'Only the existing LP32_003 pair is authorized')
    source = receipt['Arow']['source']
    prepared_A = dict(path=source['image_path'], sha256=source['image_sha256'])
    original_B = receipt['Brow']['image']
    require(original_B == receipt['B_original'], 'LP original B bindings disagree')
    for supplied, expected, name in ((source_B_ref, original_B, 'B canvas'),
                                     (target_A_ref, prepared_A, 'entire same prepared A512 as LP')):
        require(Path(supplied['path']).resolve() == Path(expected['path']).resolve()
            and supplied['sha256'] == expected['sha256'], 'Exact LP receipt ' + name + ' binding required')
        require(sha(supplied['path']) == supplied['sha256'], 'Actual ' + name + ' bytes differ')
    require(source_B_ref['sha256'] != target_A_ref['sha256'], 'Source and target roles must remain distinct')
    require(sha(receipt['output']['path']) == receipt['output']['sha256'], 'Existing LP comparison image changed')
    case_dir = Path(receipt_ref['path']).parent
    require(sha(case_dir / 'A_original.png') == target_A_ref['sha256']
        and sha(case_dir / 'B_original.png') == source_B_ref['sha256'], 'LP displayed A/B bytes must match pilot inputs')
    return dict(candidate_id='LP32_003', sample_id='train_04334', b_id='B01',
        LP_receipt=receipt_ref, source_B=source_B_ref, target_A=target_A_ref,
        source_B_info=image_info(source_B_ref), target_A_info=image_info(target_A_ref),
        original_dataset_A_not_used_as_CLFA_target=dict(path=source['original_path'], sha256=source['source_original_sha256']),
        existing_LP_Xprime=receipt['output'])


def inspect_assets():
    # Reuse the verified native loader's source/archive/weight checks; its legacy
    # fixed target is not used by this pilot and is removed from the asset record.
    assets = {k: v for k, v in native.inspect_assets().items() if k != 'target'}
    require(assets['weights']['512-inpainting-ema.ckpt']['sha256'] == BASE_SHA, 'Same original G0 required')
    attr = binding(native.REPO / 'criteria/attr_loss.py')
    require(attr['sha256'] == ATTR_SHA, 'Existing compatible FaRL attribute implementation changed')
    assets['attribute_loss_source'] = attr
    return assets


def expected_plan(receipt_ref, source_B_ref, target_A_ref):
    return dict(schema=PLAN_SCHEMA, frozen=True, case=select_case(receipt_ref, source_B_ref, target_A_ref),
        assets=inspect_assets(), wrapper=binding(__file__), native_loader=binding(native.__file__),
        repository='https://github.com/parham1998/Face-Anonymization', commit=native.COMMIT,
        upstream_defaults=native.DEFAULTS,
        sampling=dict(seed=0, empty_text=True, CFG=0, eta=1., requested_steps=45, actual_steps_required=46,
            initialization='q_sample(VAE(entire B), t=999)', concat='mask(B) plus VAE(masked B)',
            target='entire same prepared A512 used by LP, official Resize512 then FaRL Resize224/CenterCrop224; not E-only',
            FaRL_loss='sim1*MSE_tokens(C,A) - dissim0*MSE_tokens(C,B)', optim_weight=.8),
        roles=dict(background_canvas='B', appearance_prior='B canvas plus pretrained face prior',
            reference='A comprehensive FaRL features, including possible identity information',
            motion_target='A via comprehensive reference, not isolated course E'),
        comparison='existing LP32_003: B appearance plus selected A motion; image pathways differ',
        source_preparation='official Optimization directly on B512, own parser/mask; no MTCNN cropping in run',
        hard_sampler_mask_projection=False, final_B_hard_pasteback=False,
        current_Bonly_generic_Eoff_G0_used=False, official_core_modified=False,
        clean_original_G0=True, course_E_loaded=False, learned_adapter_loaded=False, LoRA_loaded=False,
        generation_budget=1, optimizer_created=False, actual_training_updates=0,
        automatic_followup=False, scale_training_authorized_by_this_plan=False,
        user_visual_gate_before_scale_training=True, quality_improvement_claimed=False,
        identity_anonymity_claimed=False)


def run(args, plan_ref, plan):
    require(args.execute and os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
        'Root-only GPU0 with existing three environment settings required')
    out = output_scope(args.out)
    out.mkdir(parents=True, exist_ok=False)
    save_new(out / 'execution_plan.json', dict(plan_ref=plan_ref, **plan))
    case = plan['case']
    report = dict(schema=TERMINAL_SCHEMA, completed=False, plan=plan_ref, producer_pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), actual_training_updates=0, optimizer_created=False,
        actual_native_inference_started=False, course_E_loaded=False, LoRA_loaded=False,
        learned_adapter_loaded=False, clean_original_G0=True, generation_budget=1,
        source_B=case['source_B'], target_A=case['target_A'],
        existing_LP_Xprime=case['existing_LP_Xprime'], upstream_defaults=native.DEFAULTS,
        sampling=plan['sampling'], generated=0, failed=0, unattempted=1,
        quality_improvement_claimed=False, identity_anonymity_claimed=False,
        automatic_followup=False, user_visual_gate_before_scale_training=True)
    model = sampler = memory = hook = clip_module = download_original = actual = None
    started = time.monotonic()
    try:
        import torch
        import numpy as np
        from PIL import Image
        from course.diffusion_sft_v1.resource import ResourceGuard
        from course.official_ab_audit_v1.memory import install_decoder_checkpointing, offload_text_encoder_after_conditioning
        guard = ResourceGuard(out / 'resources')
        os.environ.update(CLIP_DOWNLOAD_ROOT=str(native.WEIGHTS), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        os.chdir(native.REPO)
        sys.path.insert(0, str(native.REPO))
        with guard.work('import_original_CLFA', gpu_compute=False):
            from omegaconf import OmegaConf
            from torch.utils.data import DataLoader
            from torchvision import transforms
            from dataset import ImageDataset
            from main import initialize_seed
            from optimization import Optimization
            from ldm.models.diffusion.ddim import DDIMSampler
            from ldm.util import instantiate_from_config
            import clip.clip as clip_module
        download_original = clip_module._download
        def local_only_download(url, root):
            path = Path(root) / url.rsplit('/', 1)[-1]
            expected = plan['assets']['weights'].get(path.name)
            require(expected is not None and path.is_file() and sha(path) == expected['sha256'],
                'Download forbidden; verified local CLIP asset required')
            return str(path)
        clip_module._download = local_only_download
        report['download_fallback_disabled'] = True
        with guard.work('load_same_original_G0', gpu_compute=False):
            initialize_seed(0)
            checkpoint = native.WEIGHTS / '512-inpainting-ema.ckpt'
            require(not torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint), 'Unexpected checkpoint globals')
            config = OmegaConf.load(native.REPO / 'configs/stable-diffusion/v2-inpainting-inference.yaml')
            config.model.params.cond_stage_config.params.version = None
            model = instantiate_from_config(config.model)
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
            mismatch = model.load_state_dict(state, strict=False)
            del state
            require(not mismatch.missing_keys, 'Missing original G0 state keys')
            model = model.float().requires_grad_(False).eval().cuda()
            require(model.parameterization == 'eps', 'Original epsilon G0 required')
            report.update(base_checkpoint=plan['assets']['weights']['512-inpainting-ema.ckpt'],
                missing_keys=list(mismatch.missing_keys), unexpected_keys=list(mismatch.unexpected_keys), precision='FP32')
        with guard.work('cache_original_empty_text'), torch.no_grad():
            empty = model.cond_stage_model.encode(['']).detach()
            uc = model.get_unconditional_conditioning(1, '').detach()
            require(torch.equal(empty, uc), 'Original empty cond/uncond differ')
            report['text_offload'] = offload_text_encoder_after_conditioning(model, [empty, uc])
            def cached_empty(text):
                require(text in ('', ['']), 'Original empty text only')
                return empty.clone()
            model.cond_stage_model.encode = cached_empty
        with guard.work('load_original_FaRL', gpu_compute=False):
            sampler = DDIMSampler(model, torch.device('cuda:0'))
            sampler.attribute_loss.float().requires_grad_(False).eval()
            memory = install_decoder_checkpointing(model, attribute_loss=sampler.attribute_loss, checkpoint_farl=False)
        versions = [(p, p._version) for module in (model, sampler.attribute_loss) for p in module.parameters()]
        def frozen():
            return all(not p.requires_grad and p.grad is None and p._version == version for p, version in versions)
        def tensor_sha(value):
            value = value.detach().cpu().contiguous()
            return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
                + value.view(torch.uint8).numpy().tobytes()).hexdigest()
        actual = dict(completed_DDIM_steps=0, unet_calls=0, gradient_norms=[], input_role_checks=[])
        original_gradient, original_sample = sampler.attr_opt, sampler.sample
        def measured_gradient(x0, image, target_image, sim_weight, dissim_weight, optim_weight):
            require((sim_weight, dissim_weight, optim_weight) == (1, 0., .8), 'Original FaRL weights changed')
            roles = dict(source_B_tensor_sha256=tensor_sha(image), target_A_tensor_sha256=tensor_sha(target_image))
            require(roles == actual['expected_input_tensors'], 'Actual FaRL source B / reference A roles changed')
            actual['input_role_checks'].append(roles)
            gradient = original_gradient(x0, image, target_image, sim_weight, dissim_weight, optim_weight)
            require(bool(torch.isfinite(gradient).all()), 'Nonfinite original FaRL gradient')
            actual['gradient_norms'].append(float(gradient.float().norm()))
            return gradient
        def measured_sample(*positional, **keywords):
            require(keywords.get('mask') is None and keywords.get('x0') is None, 'Preserve original sampler without hard mask projection')
            callback = keywords.get('callback')
            def after_step(step):
                actual['completed_DDIM_steps'] += 1
                if callback is not None:
                    callback(step)
            keywords['callback'] = after_step
            return original_sample(*positional, **keywords)
        sampler.attr_opt, sampler.sample = measured_gradient, measured_sample
        hook = model.model.diffusion_model.register_forward_hook(
            lambda *_: actual.update(unet_calls=actual['unet_calls'] + 1))
        source_dir = out / 'source_B'
        source_dir.mkdir()
        B_copy = source_dir / ('B' + Path(case['source_B']['path']).suffix)
        A_copy = out / ('target_A' + Path(case['target_A']['path']).suffix)
        shutil.copyfile(case['source_B']['path'], B_copy)
        shutil.copyfile(case['target_A']['path'], A_copy)
        require(sha(B_copy) == case['source_B']['sha256'] and sha(A_copy) == case['target_A']['sha256'],
            'Exact LP B / prepared A512 input copies required')
        transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(),
            transforms.Normalize([.5] * 3, [.5] * 3)])
        data = ImageDataset(str(source_dir), str(A_copy), transform)
        require(len(data) == 1, 'Only one B canvas may be sampled')
        name, source_tensor, target_tensor = data[0]
        require(name == 'B', 'One B output name required')
        actual['expected_input_tensors'] = dict(source_B_tensor_sha256=tensor_sha(source_tensor.unsqueeze(0)),
            target_A_tensor_sha256=tensor_sha(target_tensor.unsqueeze(0)))
        options = SimpleNamespace(**native.DEFAULTS, device=torch.device('cuda:0'),
            dataloader=DataLoader(data, batch_size=1, shuffle=False), source_dir=str(source_dir),
            target_path=str(A_copy), anonymized_image_dir=str(out))
        operation = Optimization(options, sampler, initialize_seed)
        original_mask = operation.create_mask_with_exclusions
        def measured_mask(*positional, **keywords):
            mask = original_mask(*positional, **keywords)
            Image.fromarray((mask.detach().cpu().squeeze().numpy() * 255).astype(np.uint8)).save(out / 'editable_B_mask.png')
            actual['editable_B_mask_pixels'] = int(mask.sum())
            return mask
        operation.create_mask_with_exclusions = measured_mask
        report.update(actual_native_inference_started=True, unattempted=0)
        with guard.work('one_original_CLFA_edit_B_reference_A'):
            operation.run()
        output = out / 'images/B.png'
        with Image.open(output) as image:
            image.load()
            require(image.mode == 'RGB' and image.size == (512, 512), 'Original RGB512 output required')
        require(actual['completed_DDIM_steps'] == actual['unet_calls'] == len(actual['gradient_norms'])
            == len(actual['input_role_checks']) == 46,
            'Exactly46 native UNet/gradient/step calls required')
        require(frozen(), 'G0/FaRL parameters changed')
        for _, ref in plan['assets']['core'].items():
            require(sha(ref['path']) == ref['sha256'], 'Original upstream source changed')
        require(sha(B_copy) == sha(case['source_B']['path']) == case['source_B']['sha256']
            and sha(A_copy) == sha(case['target_A']['path']) == case['target_A']['sha256'],
            'Actual source/target images changed')
        save_new(out / 'inference_audit.json', actual)
        report.update(completed=True, generated=1, output=binding(output),
            editable_B_mask=binding(out / 'editable_B_mask.png'), inference_audit=binding(out / 'inference_audit.json'),
            actual_DDIM_steps=46, actual_UNet_calls=46, actual_FaRL_gradient_calls=46,
            G0_FaRL_weights_frozen_at_end=True)
    except BaseException as error:
        report.update(completed=False, failed=int(report['actual_native_inference_started']),
            error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
        partial_output = out / 'images/B.png'
        if partial_output.is_file():
            report['retained_output_after_failure'] = binding(partial_output)
    finally:
        try:
            if hook is not None:
                hook.remove()
            if memory is not None:
                report['memory'] = memory.report()
                memory.restore()
            if clip_module is not None and download_original is not None:
                clip_module._download = download_original
        except BaseException as error:
            report.update(completed=False, cleanup_error=type(error).__name__ + ': ' + str(error))
        if actual is not None and not (out / 'inference_audit.json').exists():
            save_new(out / 'inference_audit.json', actual)
            report['inference_audit'] = binding(out / 'inference_audit.json')
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        save_new(out / 'terminal_report.json', report)
    print(json.dumps(dict(completed=report['completed'], generated=report['generated'],
        actual_training_updates=0, terminal=binding(out / 'terminal_report.json'))))
    return 0 if report['completed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lp-receipt', 'source-b', 'target-a', 'plan'):
        parser.add_argument('--' + name)
        parser.add_argument('--' + name + '-sha256')
    parser.add_argument('--freeze-plan-out')
    parser.add_argument('--out')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    def reference(name):
        name = name.replace('-', '_')
        path, digest = getattr(args, name), getattr(args, name + '_sha256')
        require(path and digest, 'Exact input and SHA required: ' + name)
        return dict(path=str(Path(path).resolve()), sha256=digest)
    plan = expected_plan(reference('lp-receipt'), reference('source-b'), reference('target-a'))
    plan_ref = reference('plan') if args.plan else None
    if plan_ref is not None:
        require(read_bound(plan_ref) == plan, 'Frozen one-image direction plan changed')
    if not args.execute:
        result = dict(schema='clfa_direction_single_pilot_CPU_inspection_v1', valid=True,
            models_loaded=False, GPU_used=False, actual_training_updates=0,
            generation_budget=1, sampling_executed=False, case=plan['case'],
            sampling=plan['sampling'], roles=plan['roles'], wrapper=binding(__file__))
        if args.freeze_plan_out:
            out = output_scope(args.freeze_plan_out)
            out.mkdir(parents=True, exist_ok=False)
            save_new(out / 'plan.json', plan)
            result['plan'] = binding(out / 'plan.json')
            save_new(out / 'CPU_inspection.json', result)
        print(json.dumps(result))
        return 0
    require(plan_ref is not None and args.out and not args.freeze_plan_out,
        'Root execution needs the exact frozen plan and exclusive output')
    return run(args, plan_ref, plan)


if __name__ == '__main__':
    raise SystemExit(main())
