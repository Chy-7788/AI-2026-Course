"""Root-only native SD2 runtime. Importing this module loads no networks.

Course samples accept B and detached E63 only. Full A is an explicit optional
FaRL reference for the separately labelled native comparison.
"""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from course.bcanvas_motion_v1.common import ROOT, BASE_SHA, binding, read_bound, require, save_new, sha
from tools import native_repo_baseline_v1_clfa as native


def tensor_sha(value):
    import torch
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
        + value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


class Runtime:
    def __init__(self, out, assets, *, load_farl=False):
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True',
            'Root-only original GPU0/resource environment required')
        import torch
        from course.diffusion_sft_v1.resource import ResourceGuard
        from course.official_ab_audit_v1.memory import install_decoder_checkpointing, offload_text_encoder_after_conditioning
        self.torch, self.out, self.assets = torch, Path(out), assets
        self.out.mkdir(parents=True, exist_ok=False)
        self.guard = ResourceGuard(self.out / 'resources')
        self.parsers, self.B_cache, self.E_cache = {}, {}, {}
        self.attributes = None; self.attributes_versions = []
        self.farl = None; self.memory = None; self.clip_module = None; self.clip_download = None
        self.sampling = False; self.sample_audit = None; self.unet_calls = 0
        os.environ.update(CLIP_DOWNLOAD_ROOT=str(native.WEIGHTS), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        os.chdir(native.REPO); sys.path.insert(0, str(native.REPO))
        with self.guard.work('import_native_SD2', gpu_compute=False):
            from omegaconf import OmegaConf
            from ldm.util import instantiate_from_config
            from ldm.models.diffusion.ddim import DDIMSampler
            from ldm.modules.diffusionmodules.util import noise_like
            from main import initialize_seed
            from optimization import Optimization
            from FaceParsing.interface import FaceParsing
            from torchvision import transforms
            import clip.clip as clip_module
        self.seed, self.Optimization, self.FaceParsing = initialize_seed, Optimization, FaceParsing
        self.transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(),
            transforms.Normalize([.5] * 3, [.5] * 3)])
        self.clip_module, self.clip_download = clip_module, clip_module._download
        def local_only_download(url, root):
            path = Path(root) / url.rsplit('/', 1)[-1]
            expected = assets['weights'].get(path.name)
            require(expected is not None and path.is_file() and sha(path) == expected['sha256'], 'Download forbidden')
            return str(path)
        clip_module._download = local_only_download
        with self.guard.work('load_same_clean_G0', gpu_compute=False):
            self.seed(0)
            checkpoint = native.WEIGHTS / '512-inpainting-ema.ckpt'
            require(sha(checkpoint) == BASE_SHA and not torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint),
                'Exact safe original G0 required')
            config = OmegaConf.load(native.REPO / 'configs/stable-diffusion/v2-inpainting-inference.yaml')
            config.model.params.cond_stage_config.params.version = None
            model = instantiate_from_config(config.model)
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
            mismatch = model.load_state_dict(state, strict=False); del state
            require(not mismatch.missing_keys and model.parameterization == 'eps' and model.num_timesteps == 1000,
                'Complete original epsilon G0 required')
            self.model = model.float().requires_grad_(False).eval().cuda()
        with self.guard.work('cache_identical_empty_text'), torch.no_grad():
            self.empty = model.cond_stage_model.encode(['']).detach()
            uc = model.get_unconditional_conditioning(1, '').detach()
            require(torch.equal(self.empty, uc), 'Native empty cond and uc differ')
            self.text_offload = offload_text_encoder_after_conditioning(model, [self.empty, uc])
            def cached_empty(text):
                require(text in ('', ['']), 'Only empty text allowed')
                return self.empty.clone()
            model.cond_stage_model.encode = cached_empty
        self.base_versions = [(p, p._version) for p in self.model.parameters()]
        self.memory = install_decoder_checkpointing(model, checkpoint_farl=False)
        owner = self
        class Sampler(DDIMSampler):
            def __init__(sampler):
                sampler.model = model; sampler.ddpm_num_timesteps = model.num_timesteps
                sampler.schedule = 'linear'; sampler.device = torch.device('cuda:0'); sampler.attribute_loss = None
            def p_sample_ddim(sampler, x, c, t, index, **kwargs):
                require(owner.sampling, 'Sampling must run through the audited entry')
                with torch.random.fork_rng(devices=[0]):
                    step_noise = noise_like(x.shape, x.device, kwargs.get('repeat_noise', False))
                owner.sample_audit['step_noise_sha256'].append(tensor_sha(step_noise))
                owner.sample_audit['timesteps'].append(int(t[0]))
                return super().p_sample_ddim(x, c, t, index, **kwargs)
            def attr_opt(sampler, x0, image, target_image, sim_weight, dissim_weight, optim_weight):
                if not owner.sample_audit['FaRL_on']:
                    require((sim_weight, dissim_weight, optim_weight) == (0., 0., 0.) and target_image is None,
                        'Course inference must have no full-A reference or FaRL correction')
                    owner.sample_audit['zero_correction_calls'] += 1
                    return torch.zeros_like(x0)
                require((sim_weight, dissim_weight, optim_weight) == (1., 0., .8), 'Original FaRL coefficients required')
                require(tensor_sha(image) == owner.sample_audit['source_B_tensor_sha256']
                    and tensor_sha(target_image) == owner.sample_audit['target_A_tensor_sha256'], 'Native input roles changed')
                gradient = super().attr_opt(x0, image, target_image, sim_weight, dissim_weight, optim_weight)
                require(bool(torch.isfinite(gradient).all()), 'Nonfinite FaRL gradient')
                owner.sample_audit['FaRL_gradient_norms'].append(float(gradient.double().norm()))
                return gradient
        self.sampler = Sampler()
        def count_forward(module, args, kwargs):
            self.unet_calls += 1
            if self.sampling:
                audit = self.sample_audit
                require(args[0].shape == (2, 9, 64, 64)
                    and torch.equal(kwargs['context'], self.empty.repeat(2, 1, 1)), 'Actual native CFG0 empty rows differ')
                audit['UNet_calls'] += 1
        self.forward_hook = model.model.diffusion_model.register_forward_pre_hook(count_forward, with_kwargs=True)
        if load_farl: self.load_farl()
        save_new(self.out / 'model_audit.json', dict(base=binding(checkpoint), missing_keys=list(mismatch.missing_keys),
            unexpected_keys=list(mismatch.unexpected_keys), empty_text_sha256=tensor_sha(self.empty),
            text_offload=self.text_offload, E_extractor_loaded=False, E_is_frozen_cached_features=True,
            precision='FP32', clean_G0=True, downloads_allowed=False, actual_updates=0))

    def rgb(self, reference):
        from PIL import Image
        require(sha(reference['path']) == reference['sha256'], 'Input bytes changed')
        with Image.open(reference['path']) as image:
            require(image.mode == 'RGB' and image.size == (512, 512), 'RGB512 required')
            return self.transform(image).unsqueeze(0).cuda()

    def load_farl(self):
        if self.farl is None:
            with self.guard.work('load_original_FaRL', gpu_compute=False):
                from criteria.attr_loss import AttrLoss
                self.farl = AttrLoss(feat_ext='farl').float().requires_grad_(False).eval().cuda()
                self.sampler.attribute_loss = self.farl
                self.farl_versions = [(p, p._version) for p in self.farl.parameters()]

    def prepare_E(self, motion_ref):
        require(sha(motion_ref['path']) == motion_ref['sha256'], 'Frozen E artifact changed')
        if motion_ref['sha256'] not in self.E_cache:
            state = self.torch.load(motion_ref['path'], map_location='cpu', weights_only=True)
            value = state['E63'].detach().float().cpu()
            require(value.shape == (1, 63) and bool(value.isfinite().all()), 'Detached finite course E63 required')
            self.E_cache[motion_ref['sha256']] = value
        return self.E_cache[motion_ref['sha256']].clone()

    def extract_E(self, Arow):
        """Separate frozen E preparation. A pixels never enter G or its VAE."""
        import types
        import numpy as np
        from PIL import Image
        from course.naturalness_deterministic_policy_v1.policy import fixed_crop256_cpu, mp_forward_cpu_crop
        from course.models.nonidentity_deca import axis_angle_to_matrix
        torch = self.torch; source = Arow['source']
        ref = dict(path=source['image_path'], sha256=source['image_sha256'])
        require(sha(ref['path']) == ref['sha256'], 'A pixels for frozen E changed')
        dest = self.out / ('A_features_' + Arow['sample_id']); dest.mkdir()
        if self.attributes is None:
            from course.models.geometry_affine_dp2_v1 import FullGeometryAttributesV1
            with self.guard.work('load_frozen_course_E', gpu_compute=False):
                self.attributes = FullGeometryAttributesV1().cuda().requires_grad_(False).eval()
                self.attributes.mp.forward = types.MethodType(mp_forward_cpu_crop, self.attributes.mp)
                self.attributes_versions = [(p,p._version) for p in self.attributes.parameters()]
        with self.guard.work('extract_actual_frozen_course_E'), torch.no_grad():
            with Image.open(ref['path']) as image:
                require(image.mode == 'RGB' and image.size == (512,512), 'Actual prepared A512 required')
                pixels = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)[None].float().cuda()/255.
            measured = self.attributes(fixed_crop256_cpu(pixels, source['face_box_xyxy_norm']), source['source_roi'])
            require(bool((measured['presence_logit']>0).all()) and bool(measured['geometry_valid'].all()), 'Actual A course E unavailable')
            values = dict(expression=measured['expression'].detach(), rotation=axis_angle_to_matrix(measured['head']).detach(),
                geometry=measured['geometry'].detach())
            E = torch.cat((values['expression'], values['rotation'].flatten(1), values['geometry']), dim=1)
            require(E.shape == (1,63) and bool(E.isfinite().all()), 'Finite actual63 E required')
        torch.save(dict(**{k:v.cpu() for k,v in values.items()}, E63=E.cpu()), dest/'motion_only.pt')
        receipt = dict(sample_id=Arow['sample_id'], A_input=ref, motion_only=binding(dest/'motion_only.pt'),
            E63_sha256=tensor_sha(E), A_RGB_to_G=False, A_VAE_encode_count=0, FaRL_A_forward_count=0,
            actual_updates=0, frozen_E=True, old_pool_metadata_used_as_current_E=False,
            A_own_crop=dict(face_box_xyxy_norm=source['face_box_xyxy_norm'], source_roi=source['source_roi']))
        save_new(dest/'receipt.json',receipt)
        return dict(E63=E.cpu(), motion_only=receipt['motion_only'], receipt=binding(dest/'receipt.json'))

    def prepare_B(self, row):
        from PIL import Image
        import numpy as np
        torch = self.torch; key = row['image']['sha256']
        if key in self.B_cache: return self.B_cache[key]
        dest = self.out / ('B_' + key[:12]); dest.mkdir()
        with self.guard.work('native_B_only_preparation'), torch.no_grad():
            # Preserve original Optimization.run's RNG order, including parser construction.
            self.seed(0)
            B = self.rgb(row['image'])
            parser = self.FaceParsing(torch.device('cuda:0')).requires_grad_(False).eval()
            pred = parser(B)
            operation = self.Optimization(SimpleNamespace(**native.DEFAULTS, device=torch.device('cuda:0'),
                dataloader=None, source_dir='B_only', target_path='unused', anonymized_image_dir=str(dest)), self.sampler, self.seed)
            mask = operation.create_mask_with_exclusions(pred, native.DEFAULTS['masks'], [3],
                dilation_kernel=7, dilate=True).float().reshape(1, 1, 512, 512)
            require(0 < float(mask.sum()) < 512 * 512, 'Nonempty native B mask required')
            pieces = []
            for name in self.model.concat_keys:
                if name == self.model.masked_image_key:
                    part = self.model.get_first_stage_encoding(self.model.encode_first_stage(B * (1-mask)))
                else:
                    require(name == 'mask', 'Unknown native concat key')
                    part = torch.nn.functional.interpolate(mask, size=(64, 64))
                pieces.append(part)
            concat = torch.cat(pieces, dim=1).detach()
            latent = self.model.get_first_stage_encoding(self.model.encode_first_stage(B)).detach()
            rng = dict(cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).cpu().clone())
        Image.fromarray((mask[0,0].cpu().numpy()*255).astype(np.uint8)).save(dest / 'mask.png')
        payload = dict(B=B.detach().cpu(), B_concat=concat.cpu(), B_latent=latent.cpu(), mask=mask.cpu(), rng_after_Blatent=rng)
        torch.save(payload, dest / 'conditioning.pt')
        ref = dict(B_input=row['image'], native_masks=native.DEFAULTS['masks'], excluded_masks=[3], dilation_kernel=7,
            B_concat_sha256=tensor_sha(concat), B_latent_sha256=tensor_sha(latent), mask_sha256=tensor_sha(mask),
            condition=binding(dest / 'conditioning.pt'), mask=binding(dest / 'mask.png'),
            RNG_order='seed0; construct parser; B parse; masked-B VAE; full-B VAE; save RNG before q999',
            A_pixels_read=0, hard_projection=False, actual_training_updates=0)
        save_new(dest / 'receipt.json', ref)
        self.parsers[key] = parser
        self.B_cache[key] = dict(**payload, receipt=binding(dest / 'receipt.json'))
        return self.B_cache[key]

    def condition(self, prepared_B, device=None):
        device = device or self.empty.device
        return dict(c_concat=[prepared_B['B_concat'].to(device).detach()], c_crossattn=[self.empty.to(device)])

    def check_frozen(self):
        require(all(not p.requires_grad and p.grad is None and p._version == v for p, v in self.base_versions),
            'Original G0 parameters changed')
        for parser in self.parsers.values():
            require(not parser.training and not any(p.requires_grad or p.grad is not None for p in parser.parameters()), 'Parser must remain frozen')
        if self.farl is not None:
            require(all(not p.requires_grad and p.grad is None and p._version == v for p, v in self.farl_versions), 'FaRL changed')
        require(all(not p.requires_grad and p.grad is None and p._version == v for p,v in self.attributes_versions), 'Frozen E changed')

    def sample(self, prepared_B, E63, seed=0, *, weights_on=True, farl_target=None):
        from course.diffusion_sft_v1.lora import enabled
        torch = self.torch
        require(seed == 0 and not self.sampling, 'One fixed native seed0 sample at a time')
        E = E63.to(self.empty.device).detach()
        require(E.shape == (1, 63) and bool(E.isfinite().all()), 'Finite course E63 required')
        A = None
        if farl_target is not None:
            self.load_farl(); A = self.rgb(farl_target)
        audit = dict(schema='clfa_direction_actual_sampling_v1', seed=0, FaRL_on=farl_target is not None,
            A_RGB_reads=int(farl_target is not None), A_RGB_to_UNet=False, A_VAE_encodes=0,
            E_sha256=tensor_sha(E), E_row_sha256=[tensor_sha(E)]*2, E_applied_to_uc_and_c=weights_on,
            B_concat_sha256=tensor_sha(prepared_B['B_concat']), B_latent_sha256=tensor_sha(prepared_B['B_latent']),
            mask_sha256=tensor_sha(prepared_B['mask']), empty_text_sha256=tensor_sha(self.empty),
            source_B_tensor_sha256=tensor_sha(prepared_B['B']), target_A_tensor_sha256=tensor_sha(A) if A is not None else None,
            step_noise_sha256=[], timesteps=[], UNet_calls=0, FaRL_gradient_norms=[], zero_correction_calls=0,
            CFG=0., eta=1., hard_sampler_projection=False, final_B_pasteback=False, weights_on=weights_on)
        self.sample_audit = audit; traces = []
        B = prepared_B['B'].to(self.empty.device)
        with self.guard.work('sample_native' if A is not None else 'sample_course_E_only'), torch.no_grad():
            torch.set_rng_state(prepared_B['rng_after_Blatent']['cpu'])
            torch.cuda.set_rng_state(prepared_B['rng_after_Blatent']['cuda'], 0)
            latent_B = prepared_B['B_latent'].to(self.empty.device)
            with torch.random.fork_rng(devices=[0]): initial_noise = torch.randn_like(latent_B)
            initial = self.model.q_sample(latent_B, torch.tensor([999], device=self.empty.device))
            audit.update(initial_noise_sha256=tensor_sha(initial_noise), initial_latent_sha256=tensor_sha(initial))
            condition = self.condition(prepared_B)
            self.sampling = True
            try:
                with enabled(self.model, weights_on), self.e_branch.bind(E.repeat(2,1), enabled=weights_on, trace=traces):
                    latent, _ = self.sampler.sample(45, 1, [4,64,64], condition, verbose=False,
                        eta=1., unconditional_guidance_scale=0., unconditional_conditioning=condition,
                        x_T=initial, _t=1000, log_every_t=1, image=B, target_image=A,
                        sim_weight=1. if A is not None else 0., dissim_weight=0., optim_weight=.8 if A is not None else 0.)
                result = self.model.decode_first_stage(latent).clamp(-1,1)
            finally: self.sampling = False
        require(audit['UNet_calls'] == len(audit['step_noise_sha256']) == 46 and bool(result.isfinite().all()), 'Exact finite46 sampling required')
        require(len(traces) == (92 if weights_on else 0), 'Both actual E sites must run at every step')
        for item in traces:
            require(item['actual_captured_E_row_sha256'] == [tensor_sha(E)]*2, 'Actual E must reach both CFG0 rows')
        audit['actual_E_site_traces'] = traces
        require((len(audit['FaRL_gradient_norms']),audit['zero_correction_calls']) == ((46,0) if A is not None else (0,46)), 'Actual correction arm differs')
        self.check_frozen()
        return dict(output_tensor=result.detach().cpu(), audit=audit)

    def close(self):
        if getattr(self, 'forward_hook', None) is not None: self.forward_hook.remove()
        if self.memory is not None: self.memory.restore()
        if self.clip_module is not None: self.clip_module._download = self.clip_download
