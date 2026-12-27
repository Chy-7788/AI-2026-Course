"""Explicit four-map Runtime for the unchanged CLFA SD2 inpainting model.

Importing this module loads no networks.  Construction remains root-only and
uses the original ResourceGuard.  The new G-owned route accepts detached motion
maps, never A/LivePortrait RGB, E63, or a FaRL reference.  Old Runtime, sampler,
checkpoints and outputs are not modified or silently made compatible.
"""
from __future__ import annotations

from pathlib import Path

from course.bcanvas_motion_v1.common import require
from course.clfa_direction_sft_v1.runtime import Runtime as NativeRuntime, tensor_sha


class Runtime(NativeRuntime):
    def __init__(self, out, assets, *, load_farl=False):
        require(load_farl is False, 'Spatial course Runtime forbids FaRL')
        # The native constructor changes cwd.  Preserve the caller's actual out.
        super().__init__(Path(out).absolute(), assets, load_farl=False)
        self.spatial_route = None
        self.trainables = None
        self.last_prediction_audit = None

    def load_farl(self):
        raise ValueError('Spatial course Runtime does not load FaRL or full-A RGB')

    def prepare_E(self, motion_ref):
        raise ValueError('E63 is incompatible; supply explicit four-scale motion maps')

    def extract_E(self, Arow):
        raise ValueError('Frozen motion extraction is separate from this G Runtime')

    def install_trainables(self, seed=20261030):
        """Install checkpoint compatibility, native rank4 LoRA and spatial G once."""
        from course.ab_condition_v1.train_preflight import install_unet_nonreentrant_checkpointing
        from .adapter import install

        require(seed == 20261030 and self.spatial_route is None and self.trainables is None,
                'One fresh spatial installation with the fixed private seed is required')
        unet = self.model.model.diffusion_model
        require(not any(p.requires_grad for p in self.model.parameters())
                and all(not module.training for module in self.model.modules()),
                'Freeze the entire clean G0 and retain eval behavior before installing')
        self.check_frozen()
        self.training_checkpointing = install_unet_nonreentrant_checkpointing(unet)
        # install() itself injects native LoRA.  Calling inject() here as well
        # would wrap 128 projections twice and is explicitly forbidden.
        self.spatial_route, self.trainables = install(unet, seed=seed)
        self.model.eval()
        self.check_frozen()
        return self.trainables

    def check_frozen(self):
        super().check_frozen()
        named = getattr(self, 'trainables', None)
        if named is None:
            return
        from .adapter import assert_trainable_scope

        assert_trainable_scope(self.model.model.diffusion_model, named)
        require({id(p) for p in self.model.parameters() if p.requires_grad}
                == {id(p) for p in named.values()},
                'Whole-model trainable whitelist must equal the 266 spatial/native-LoRA tensors')
        require(all(not module.training for module in self.model.modules()),
                'Retain eval behavior for every frozen and trainable G module')
        require(self.farl is None and self.attributes is None,
                'No FaRL or old E63 extractor may be loaded in the spatial Runtime')

    def _installed(self):
        require(self.spatial_route is not None and self.trainables is not None,
                'Call install_trainables() exactly once on clean G0 first')
        require(not self.spatial_route._bound, 'Overlapping spatial Runtime calls are forbidden')

    def _maps(self, maps, *, weights_on, batch):
        from .adapter import SITES

        if maps is None:
            require(not weights_on, 'Enabled spatial G requires explicit maps')
            return {}, None
        require(self.spatial_route.adapter.validate_maps(maps) == batch,
                'Runtime motion maps must have the actual native batch size')
        return {scale: tensor_sha(maps[scale]) for scale, _, _ in SITES}, maps

    def _verify_traces(self, traces, hashes, *, batch, repetitions, weights_on):
        from .adapter import SITES

        expected = list(SITES) * repetitions if weights_on else []
        require(len(traces) == len(expected), 'Actual four-site spatial invocation count differs')
        for row, (scale, index, channels) in zip(traces, expected):
            require(row['site'] == f'input_blocks.{index}' and row['scale'] == scale
                    and row['map_shape'] == [batch, 42, scale, scale]
                    and row['native_shape'] == [batch, channels, scale, scale]
                    and row['explicit_checkpoint_map'] is True
                    and row['actual_captured_map_row_sha256'] == [hashes[scale]] * batch
                    and row['actual_map_rows_identical'] is True
                    and row['native_projection_count'] == 128
                    and row['native_lora_enabled_all'] is True,
                    'Actual detached maps/native projection flags differ at an encoder site')

    def _native_input_hook(self, prepared_B, *, batch, weights_on, records,
                           expected_state=None, expected_timestep=None):
        """Audit the actual 9-channel input after native DiffusionWrapper concat."""
        torch = self.torch
        concat = prepared_B['B_concat'].to(self.empty.device).detach()
        require(concat.shape == (1, 5, 64, 64) and concat.dtype == torch.float32
                and bool(concat.isfinite().all()), 'Actual detached native B context must be [1,5,64,64] FP32')
        expected_concat = concat.repeat(batch, 1, 1, 1)
        expected_context = self.empty.repeat(batch, 1, 1)

        def hook(module, args, kwargs):
            actual = args[0]
            actual_t = kwargs.get('timesteps', args[1] if len(args) > 1 else None)
            flags = tuple(bool(item.enabled) for item in self.spatial_route.native_lora.values())
            require(len(flags) == 128 and all(flag is weights_on for flag in flags),
                    'All actual 128 native LoRA flags must match this prediction arm')
            require(actual.shape == (batch, 9, 64, 64)
                    and torch.equal(actual[:, 4:], expected_concat)
                    and torch.equal(kwargs['context'], expected_context),
                    'Actual native latent/context/empty-text concatenation changed')
            if expected_state is not None:
                require(torch.equal(actual[:, :4], expected_state), 'Actual native noisy target state changed')
            if expected_timestep is not None:
                require(torch.equal(actual_t, expected_timestep), 'Actual native timestep changed')
            if batch == 2:
                require(torch.equal(actual[0], actual[1]) and torch.equal(actual_t[0], actual_t[1]),
                        'Native CFG0 must receive identical uc/c latent, B-context and timestep rows')
            records.append(dict(
                native_input_shape=list(actual.shape),
                B_concat_row_sha256=[tensor_sha(row[None]) for row in actual[:, 4:]],
                empty_context_sha256=tensor_sha(kwargs['context']),
                timestep=[int(item) for item in actual_t.detach().cpu()],
                native_projection_count=len(flags),
                native_lora_enabled_all=all(flags), native_lora_disabled_all=not any(flags),
                native_CFG_rows_identical=bool(batch == 2 and torch.equal(actual[0], actual[1]))))
        return self.model.model.diffusion_model.register_forward_pre_hook(hook, with_kwargs=True)

    def predict(self, prepared_B, maps, state, timestep, *, weights_on=True):
        """One standard epsilon prediction; differentiable controls are forbidden.

        Checkpointed map tensors are explicit graph inputs.  A grad-enabled on
        call requires the normal LoRA-on entry state so that the scope restores
        that same state before later backward recomputation.
        """
        from course.diffusion_sft_v1.lora import enabled

        self._installed()
        torch = self.torch
        require(type(weights_on) is bool and not self.sampling, 'One explicit prediction arm at a time')
        require(not torch.is_grad_enabled() or weights_on, 'Raw-G0 controls must run inside no_grad')
        require(state.shape == (1, 4, 64, 64) and state.device == self.empty.device
                and state.dtype == torch.float32 and bool(state.isfinite().all()),
                'Explicit finite FP32 [1,4,64,64] noisy target state required')
        require(timestep.shape == (1,) and timestep.dtype == torch.long
                and timestep.device == state.device and bool(((timestep >= 0) & (timestep < 1000)).all()),
                'Explicit native integer timestep in [0,999] required')
        if torch.is_grad_enabled():
            require(all(item.enabled is True for item in self.spatial_route.native_lora.values()),
                    'Grad-enabled native LoRA flags must stay on through backward')
        hashes, maps = self._maps(maps, weights_on=weights_on, batch=1)
        self.check_frozen()
        traces, inputs = [], []
        hook = self._native_input_hook(prepared_B, batch=1, weights_on=weights_on, records=inputs,
                                       expected_state=state, expected_timestep=timestep)
        before_calls = self.unet_calls
        audit = dict(schema='lp_spatial_condition006_actual_prediction_v1',
                     weights_on=weights_on, map_row_sha256=hashes, spatial_site_traces=traces,
                     native_input_traces=inputs, A_RGB_to_G=False, A_VAE_encodes=0,
                     FaRL_on=False, E63_compatible=False, status='running')
        self.last_prediction_audit = audit
        try:
            with enabled(self.model, weights_on), self.spatial_route.bind(maps, enabled=weights_on, trace=traces):
                value = self.model.apply_model(state, timestep, self.condition(prepared_B, state.device))
            self._verify_traces(traces, hashes, batch=1, repetitions=1, weights_on=weights_on)
            require(self.unet_calls - before_calls == len(inputs) == 1
                    and value.shape == state.shape and bool(value.isfinite().all()),
                    'One finite native epsilon prediction required')
            audit.update(status='completed', forward_spatial_site_trace_count=len(traces),
                         UNet_calls=1, B_concat_sha256=tensor_sha(prepared_B['B_concat']),
                         state_sha256=tensor_sha(state), empty_text_sha256=tensor_sha(self.empty))
            # The trace list remains graph-owned and may gain explicit replay
            # entries at backward; forward_spatial_site_trace_count is frozen.
            return value
        except BaseException as exc:
            audit.update(status='failed', exception_type=type(exc).__name__, exception=str(exc))
            raise
        finally:
            hook.remove()
            require(not self.spatial_route._bound, 'Spatial prediction scope did not restore')
            self.check_frozen()

    def _sample_snapshot(self):
        return dict(
            parameters={name: (p._version, tensor_sha(p), p.requires_grad,
                                None if p.grad is None else tensor_sha(p.grad))
                        for name, p in self.trainables.items()},
            forwards={scale: ('forward' in block.__dict__, block.__dict__.get('forward'))
                      for scale, block in self.spatial_route.sites.items()},
            lora_flags=tuple(item.enabled for item in self.spatial_route.native_lora.values()))

    def _assert_sample_restored(self, before):
        after = self._sample_snapshot()
        require(before == after and not self.spatial_route._bound and not self.sampling,
                'Sampling changed trainable bytes/versions/gradients, LoRA flags or site callables')
        self.check_frozen()

    def sample(self, prepared_B, maps, seed=0, *, weights_on=True):
        """One native 46-step sample with the same maps in both CFG0 rows."""
        from course.diffusion_sft_v1.lora import enabled
        from .adapter import SITES

        self._installed()
        torch = self.torch
        require(seed == 0 and type(weights_on) is bool and not self.sampling,
                'One fixed native seed0 spatial sample at a time')
        hashes, maps = self._maps(maps, weights_on=weights_on, batch=1)
        cfg_maps = None if not weights_on else {scale: torch.cat([maps[scale], maps[scale]], dim=0)
                                               for scale, _, _ in SITES}
        self.check_frozen()
        before = self._sample_snapshot()
        audit = dict(
            schema='lp_spatial_condition006_actual_sampling_v1', status='running', seed=0,
            FaRL_on=False, A_RGB_reads=0, A_RGB_to_UNet=False, A_VAE_encodes=0,
            LP_RGB_to_G=False, Xprime_RGB_to_sampler=False, E63_compatible=False,
            map_row_sha256=hashes, maps_applied_to_uc_and_c=weights_on,
            B_concat_sha256=tensor_sha(prepared_B['B_concat']),
            B_latent_sha256=tensor_sha(prepared_B['B_latent']),
            mask_sha256=tensor_sha(prepared_B['mask']), empty_text_sha256=tensor_sha(self.empty),
            source_B_tensor_sha256=tensor_sha(prepared_B['B']), target_A_tensor_sha256=None,
            step_noise_sha256=[], timesteps=[], UNet_calls=0, FaRL_gradient_norms=[],
            zero_correction_calls=0, CFG=0., eta=1., hard_sampler_projection=False,
            final_B_pasteback=False, weights_on=weights_on, actual_training_updates=0)
        self.sample_audit = audit
        traces, inputs = [], []
        audit['actual_spatial_site_traces'] = traces
        audit['actual_native_input_traces'] = inputs
        hook = None
        try:
            B = prepared_B['B'].to(self.empty.device)
            hook = self._native_input_hook(prepared_B, batch=2, weights_on=weights_on, records=inputs)
            with self.guard.work('sample_course_spatial_motion_only'), torch.no_grad():
                torch.set_rng_state(prepared_B['rng_after_Blatent']['cpu'])
                torch.cuda.set_rng_state(prepared_B['rng_after_Blatent']['cuda'], 0)
                latent_B = prepared_B['B_latent'].to(self.empty.device)
                with torch.random.fork_rng(devices=[0]):
                    initial_noise = torch.randn_like(latent_B)
                initial = self.model.q_sample(latent_B, torch.tensor([999], device=self.empty.device))
                audit.update(initial_noise_sha256=tensor_sha(initial_noise), initial_latent_sha256=tensor_sha(initial))
                condition = self.condition(prepared_B)
                self.sampling = True
                try:
                    with enabled(self.model, weights_on), self.spatial_route.bind(
                            cfg_maps, enabled=weights_on, trace=traces):
                        latent, _ = self.sampler.sample(
                            45, 1, [4, 64, 64], condition, verbose=False, eta=1.,
                            unconditional_guidance_scale=0., unconditional_conditioning=condition,
                            x_T=initial, _t=1000, log_every_t=1, image=B, target_image=None,
                            sim_weight=0., dissim_weight=0., optim_weight=0.)
                    result = self.model.decode_first_stage(latent).clamp(-1, 1)
                finally:
                    self.sampling = False
            require(audit['UNet_calls'] == len(audit['step_noise_sha256'])
                    == len(audit['timesteps']) == len(inputs) == 46
                    and result.shape == (1, 3, 512, 512) and result.dtype == torch.float32
                    and bool(result.isfinite().all()), 'Exact finite RGB512 FP32 46-step native sampling required')
            self._verify_traces(traces, hashes, batch=2, repetitions=46, weights_on=weights_on)
            require(audit['FaRL_gradient_norms'] == [] and audit['zero_correction_calls'] == 46,
                    'Spatial course sampling must perform only 46 native zero corrections')
            audit.update(status='completed', output_tensor_sha256=tensor_sha(result),
                         actual_spatial_site_count=len(traces),
                         trainables_and_callables_restored=True)
            return dict(output_tensor=result.detach().cpu(), audit=audit)
        except BaseException as exc:
            audit.update(status='failed', exception_type=type(exc).__name__, exception=str(exc))
            raise
        finally:
            self.sampling = False
            if hook is not None:
                hook.remove()
            try:
                self._assert_sample_restored(before)
            except BaseException as exc:
                audit.update(status='failed', restoration_exception_type=type(exc).__name__,
                             restoration_exception=str(exc), trainables_and_callables_restored=False)
                raise
