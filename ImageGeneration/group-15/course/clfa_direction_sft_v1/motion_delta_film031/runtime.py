"""Explicit numerical LP21-delta FiLM Runtime on the unchanged native SD2 G0.

No heatmap/gate adapter is installed.  Inheritance reuses the original B/input
audit, snapshot/restoration and frozen native constructor; all condition,
scope, trace, prediction and sampling methods are replaced here.  The private
spatial_route attribute aliases film_route ONLY for those generic old helpers.
Construction remains root-only under the original GPU0/ResourceGuard/three-env
contract.  Tensor normalization provenance is checked by the bound caller.
"""
from __future__ import annotations

import math

from course.bcanvas_motion_v1.common import require
from course.clfa_direction_sft_v1.runtime import Runtime as NativeRuntime, tensor_sha
from course.clfa_direction_sft_v1.lp_spatial_condition006.runtime import Runtime as SpatialRuntime
from .adapter import (
    CONDITION_DIM, CONDITION_KIND, FILM_PARAMETERS, FILM_TENSORS,
    JOINT_PARAMETERS, JOINT_TENSORS, SITES, assert_trainable_scope, install,
)


class Runtime(SpatialRuntime):
    def __init__(self, out, assets, *, load_farl=False):
        require(load_farl is False, 'Numerical FiLM Runtime forbids FaRL and A RGB')
        self.film_route = None
        super().__init__(out, assets, load_farl=False)

    def load_farl(self):
        raise ValueError('Numerical FiLM Runtime does not load FaRL or full-A RGB')

    def prepare_E(self, motion_ref):
        raise ValueError('Old E63 is incompatible; supply caller-verified standardized LP21 delta [N,63]')

    def extract_E(self, Arow):
        raise ValueError('Frozen LP extraction and TRAIN-only delta normalization are separate from G Runtime')

    def install_trainables(self, seed=20261030):
        from course.ab_condition_v1.train_preflight import install_unet_nonreentrant_checkpointing

        require(seed == 20261030 and self.film_route is None
                and self.spatial_route is None and self.trainables is None,
                'One fresh FiLM/native-LoRA installation with fixed private seed required')
        unet = self.model.model.diffusion_model
        require(not any(p.requires_grad for p in self.model.parameters())
                and all(not module.training for module in self.model.modules()),
                'Freeze the entire clean G0 and retain eval mode before installation')
        NativeRuntime.check_frozen(self)
        self.training_checkpointing = install_unet_nonreentrant_checkpointing(unet)
        # Do NOT call SpatialRuntime.install_trainables: it installs the old
        # convolutional map route.  install() creates only native LoRA + FiLM.
        self.film_route, self.trainables = install(unet, seed=seed)
        self.spatial_route = self.film_route
        self.model.eval()
        self.check_frozen()
        return self.trainables

    def check_frozen(self):
        # Deliberately bypass SpatialRuntime.check_frozen's fixed 266/map scope.
        NativeRuntime.check_frozen(self)
        named = getattr(self, 'trainables', None)
        if named is None:
            return
        require(self.film_route is not None and self.spatial_route is self.film_route,
                'The private helper route alias must refer only to the actual FiLM route')
        assert_trainable_scope(self.model.model.diffusion_model, named)
        require({id(p) for p in self.model.parameters() if p.requires_grad}
                == {id(p) for p in named.values()},
                'Whole-model trainable whitelist must equal 264 FiLM/native-LoRA tensors')
        require(all(not module.training for module in self.model.modules()),
                'Retain eval behavior for every frozen and trainable G module')
        require(self.farl is None and self.attributes is None,
                'No FaRL, old E63 extractor or new E model may be loaded by this Runtime')

    def _installed(self):
        require(self.film_route is not None and self.spatial_route is self.film_route
                and self.trainables is not None and not self.film_route._bound,
                'One installed, serial, currently unbound FiLM route is required')

    def _delta(self, delta_standardized, *, weights_on, batch):
        if delta_standardized is None:
            require(not weights_on, 'Enabled FiLM requires an explicit standardized motion delta')
            return None, None
        require(self.film_route.adapter.validate_condition(delta_standardized) == batch,
                'Explicit FiLM delta batch must match the actual native batch')
        return tensor_sha(delta_standardized), delta_standardized

    def _maps(self, delta_standardized, *, weights_on, batch):
        # Override the inherited map-only helper: this accepts ONE [N,63]
        # tensor and intentionally rejects every old four-map dictionary.
        return self._delta(delta_standardized, weights_on=weights_on, batch=batch)

    def _verify_traces(self, traces, hashes, *, batch, repetitions, weights_on):
        expected = list(SITES) * repetitions if weights_on else []
        require(len(traces) == len(expected), 'Actual four-site FiLM invocation count differs')
        if not weights_on:
            return
        require(set(hashes) == {'condition_sha256', 'row_sha256'},
                'Explicit actual-batch and row delta hashes required')
        for row, (scale, index, channels) in zip(traces, expected):
            require(row['site'] == f'input_blocks.{index}' and row['scale'] == scale
                    and row['condition_shape'] == [batch, CONDITION_DIM]
                    and row['native_shape'] == [batch, channels, scale, scale]
                    and row['gamma_shape'] == row['beta_shape'] == [batch, channels, 1, 1]
                    and row['explicit_checkpoint_delta'] is True
                    and row['explicit_checkpoint_native_time_embedding'] is True
                    and row['condition_kind'] == CONDITION_KIND
                    and row['actual_captured_condition_sha256'] == hashes['condition_sha256']
                    and row['actual_captured_condition_row_sha256'] == [hashes['row_sha256']] * batch
                    and row['actual_condition_rows_identical'] is True
                    and row['native_projection_count'] == 128
                    and row['native_lora_enabled_all'] is True
                    and row['motion_delta_film031'] is True
                    and row['FiLM_uses_native_hidden'] is True
                    and row['FiLM_uses_time_embedding'] is False,
                    'Actual explicit FiLM delta/native features/projection flags differ at a site')
            require(all(math.isfinite(row[key]) for key in (
                'actual_condition_min', 'actual_condition_max', 'actual_condition_RMS',
                'actual_gamma_min', 'actual_gamma_max', 'actual_gamma_RMS', 'actual_gamma_max_abs',
                'actual_beta_min', 'actual_beta_max', 'actual_beta_RMS', 'actual_beta_max_abs'))
                and row['actual_condition_min'] <= row['actual_condition_max']
                and row['actual_gamma_min'] <= row['actual_gamma_max']
                and row['actual_beta_min'] <= row['actual_beta_max'],
                'Finite actual condition/gamma/beta ranges required')

    def predict(self, prepared_B, delta_standardized, state, timestep, *, weights_on=True):
        """One epsilon prediction with graph-owned numerical delta.

        A raw-G0 control requires no_grad and disables BOTH native LoRA and all
        FiLM bindings.  A grad-enabled arm retains original on flags through
        backward replay.  No teacher image, map or E extractor is consulted.
        """
        from course.diffusion_sft_v1.lora import enabled

        self._installed()
        torch = self.torch
        require(type(weights_on) is bool and not self.sampling,
                'One explicit FiLM prediction arm at a time')
        require(not torch.is_grad_enabled() or weights_on,
                'Raw-G0 prediction controls must run inside no_grad')
        require(state.shape == (1, 4, 64, 64) and state.device == self.empty.device
                and state.dtype == torch.float32 and bool(state.isfinite().all()),
                'Explicit finite FP32 [1,4,64,64] noisy target state required')
        require(timestep.shape == (1,) and timestep.dtype == torch.long
                and timestep.device == state.device
                and bool(((timestep >= 0) & (timestep < 1000)).all()),
                'Explicit native integer timestep in [0,999] required')
        if torch.is_grad_enabled():
            require(all(module.enabled is True for module in self.film_route.native_lora.values()),
                    'Native LoRA flags must remain on through grad-enabled FiLM replay')
        condition_sha, delta = self._delta(delta_standardized, weights_on=weights_on, batch=1)
        hashes = None if delta is None else dict(condition_sha256=condition_sha, row_sha256=condition_sha)
        self.check_frozen()
        traces, inputs = [], []
        hook = self._native_input_hook(prepared_B, batch=1, weights_on=weights_on, records=inputs,
                                       expected_state=state, expected_timestep=timestep)
        before_calls = self.unet_calls
        audit = dict(
            schema='motion_delta_film031_actual_prediction_v1', motion_delta_film031=True,
            weights_on=weights_on, condition_kind=CONDITION_KIND,
            actual_condition_sha256=condition_sha, condition_applied=weights_on,
            film_site_traces=traces, native_input_traces=inputs,
            A_RGB_to_G=False, A_VAE_encodes=0, FaRL_on=False,
            LP_RGB_to_G=False, Xprime_RGB_to_G=False,
            old_E63_compatible=False, heatmap_route=False, hidden_time_gate=False,
            joint_trainable_tensors=JOINT_TENSORS,
            joint_trainable_parameters=JOINT_PARAMETERS, status='running')
        self.last_prediction_audit = audit
        try:
            with enabled(self.model, weights_on), self.film_route.bind(
                    delta, enabled=weights_on, trace=traces):
                value = self.model.apply_model(state, timestep, self.condition(prepared_B, state.device))
            self._verify_traces(traces, hashes, batch=1, repetitions=1, weights_on=weights_on)
            require(self.unet_calls - before_calls == len(inputs) == 1
                    and value.shape == state.shape and bool(value.isfinite().all()),
                    'Exactly one finite native epsilon prediction required')
            audit.update(status='completed', forward_film_site_trace_count=len(traces),
                         UNet_calls=1, B_concat_sha256=tensor_sha(prepared_B['B_concat']),
                         state_sha256=tensor_sha(state), empty_text_sha256=tensor_sha(self.empty))
            # traces remains graph-owned and may gain replay entries after
            # forward returns; the original forward count above is frozen.
            return value
        except BaseException as exc:
            audit.update(status='failed', exception_type=type(exc).__name__, exception=str(exc))
            raise
        finally:
            hook.remove()
            require(not self.film_route._bound, 'FiLM prediction did not restore its binding')
            self.check_frozen()

    def sample(self, prepared_B, delta_standardized, seed=0, *, weights_on=True):
        """Original native 46-step trajectory, with the same delta in both CFG0 rows."""
        from course.diffusion_sft_v1.lora import enabled

        self._installed()
        torch = self.torch
        require(seed == 0 and type(weights_on) is bool and not self.sampling,
                'One fixed seed0 FiLM sample at a time')
        condition_sha, delta = self._delta(delta_standardized, weights_on=weights_on, batch=1)
        cfg_delta = None if not weights_on else torch.cat([delta, delta], dim=0)
        hashes = None if cfg_delta is None else dict(
            condition_sha256=tensor_sha(cfg_delta), row_sha256=condition_sha)
        self.check_frozen()
        before = self._sample_snapshot()
        audit = dict(
            schema='motion_delta_film031_actual_sampling_v1', status='running', seed=0,
            motion_delta_film031=True, condition_kind=CONDITION_KIND,
            actual_condition_sha256=condition_sha,
            actual_CFG_condition_sha256=None if hashes is None else hashes['condition_sha256'],
            delta_applied_to_uc_and_c=weights_on,
            FaRL_on=False, A_RGB_reads=0, A_RGB_to_UNet=False, A_VAE_encodes=0,
            LP_RGB_to_G=False, Xprime_RGB_to_sampler=False,
            old_E63_compatible=False, heatmap_route=False, hidden_time_gate=False,
            film_tensors=FILM_TENSORS, film_parameters=FILM_PARAMETERS,
            joint_trainable_tensors=JOINT_TENSORS,
            joint_trainable_parameters=JOINT_PARAMETERS,
            B_concat_sha256=tensor_sha(prepared_B['B_concat']),
            B_latent_sha256=tensor_sha(prepared_B['B_latent']),
            mask_sha256=tensor_sha(prepared_B['mask']), empty_text_sha256=tensor_sha(self.empty),
            source_B_tensor_sha256=tensor_sha(prepared_B['B']), target_A_tensor_sha256=None,
            step_noise_sha256=[], timesteps=[], UNet_calls=0, FaRL_gradient_norms=[],
            zero_correction_calls=0, CFG=0., eta=1., hard_sampler_projection=False,
            final_B_pasteback=False, weights_on=weights_on, actual_training_updates=0)
        self.sample_audit = audit
        traces, inputs = [], []
        audit['actual_film_site_traces'] = traces
        audit['actual_native_input_traces'] = inputs
        hook = None
        try:
            B = prepared_B['B'].to(self.empty.device)
            hook = self._native_input_hook(prepared_B, batch=2, weights_on=weights_on, records=inputs)
            with self.guard.work('sample_course_numerical_motion_FiLM_only'), torch.no_grad():
                # Preserve original native B-cache RNG and q999 initialization;
                # there is no new seed reset, projected sampler or pasteback.
                torch.set_rng_state(prepared_B['rng_after_Blatent']['cpu'])
                torch.cuda.set_rng_state(prepared_B['rng_after_Blatent']['cuda'], 0)
                latent_B = prepared_B['B_latent'].to(self.empty.device)
                with torch.random.fork_rng(devices=[0]):
                    initial_noise = torch.randn_like(latent_B)
                initial = self.model.q_sample(latent_B, torch.tensor([999], device=self.empty.device))
                audit.update(initial_noise_sha256=tensor_sha(initial_noise),
                             initial_latent_sha256=tensor_sha(initial))
                condition = self.condition(prepared_B)
                self.sampling = True
                try:
                    with enabled(self.model, weights_on), self.film_route.bind(
                            cfg_delta, enabled=weights_on, trace=traces):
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
                    and bool(result.isfinite().all()),
                    'Exact finite RGB512 FP32 native 46-step sample required')
            self._verify_traces(traces, hashes, batch=2, repetitions=46, weights_on=weights_on)
            require(audit['FaRL_gradient_norms'] == [] and audit['zero_correction_calls'] == 46,
                    'FiLM course sampling must retain exactly 46 native zero corrections')
            audit.update(status='completed', output_tensor_sha256=tensor_sha(result),
                         actual_film_site_count=len(traces), trainables_and_callables_restored=True)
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
