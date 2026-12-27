"""Same original sampler/G0, fixed native text and explicit E sidebranch.

Root alone may instantiate this runtime. No historical module global is
replaced. The single generic prompt is freshly encoded by original OpenCLIP.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
from .common import require, save_new
from .runtime import Runtime as OriginalRuntime, tensor_sha

PROMPT = 'a realistic photograph of a real person with a natural face.'


class Runtime(OriginalRuntime):
    def __init__(self, out, attributes_python):
        super().__init__(out, attributes_python)
        torch = self.torch
        from course.official_ab_audit_v1.memory import offload_text_encoder_after_conditioning
        # OriginalRuntime has already offloaded this unchanged encoder. Move
        # only the existing instance for this exact native GPU encode, then
        # offload again; no interception of memory-module globals is used.
        with self.guard.work('encode_fixed_generic_native_OpenCLIP'), torch.no_grad():
            self.model.cond_stage_model.cuda()
            generic = self.model.cond_stage_model.encode([PROMPT]).detach()
            self.generic_offload = offload_text_encoder_after_conditioning(self.model, [self.empty, generic])
        self.text_cache = {'': self.empty, PROMPT: generic}
        require(all(v.shape == (1, 77, 1024) and v.dtype == torch.float32
                    and v.device.type == 'cuda' and not v.requires_grad for v in self.text_cache.values()),
                'Original frozen FP32 77x1024 native text required')
        self.text_trace = []
        self.E_trace = []
        save_new(Path(out) / 'fixed_native_text_cache.json', dict(
            schema='bcanvas_E_sideprobe_native_text_v1',
            conditions=[dict(prompt=p, prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                             embedding_sha256=tensor_sha(v), shape=list(v.shape))
                        for p, v in self.text_cache.items()],
            frozen_original_OpenCLIP=True, historical_module_globals_changed=False,
            text_encoder_training=False, actual_training_updates=0))

    def condition_for(self, prepared, prompt):
        return dict(c_concat=[prepared['B_concat']], c_crossattn=[self.text_cache[prompt]])

    def sample(self, prepared, seed, guidance='off', *, branch_on=True):
        torch = self.torch
        require(guidance == 'off' and seed in (20261030, 20261031)
                and prepared['positive_prompt'] == PROMPT, 'Fixed two-seed generic/no-guidance diagnostic only')
        require(hasattr(self, 'e_branch'), 'Reviewed branch must be installed before sampling')
        self.current = prepared
        self.trace = []
        self.text_trace = []
        self.E_trace = []
        self.guidance_mode = 'off'
        self.seed(seed)
        uc, c = self.condition_for(prepared, ''), self.condition_for(prepared, PROMPT)
        context_expected = torch.cat((self.text_cache[''], self.text_cache[PROMPT]), 0)
        concat_expected = torch.cat((prepared['B_concat'], prepared['B_concat']), 0)
        E = prepared['E63'].to(self.empty.device).detach()
        require(E.shape == (1, 63), 'Exactly one source E required')
        E_rows = E.repeat(2, 1)
        with torch.no_grad():
            normalized = torch.cat(self.e_branch.normalized(E_rows), dim=1)
            tokens, K, V = self.e_branch.encode_E(E_rows)
        self.E_condition_audit = dict(schema='bcanvas_E_sideprobe_actual_E_token_snapshot_v1',
            actual_computation_before_sampling=True,
            raw_E_sha256=tensor_sha(E_rows), raw_E_row_sha256=[tensor_sha(r[None]) for r in E_rows],
            normalized_E_sha256=tensor_sha(normalized), normalized_E_row_sha256=[tensor_sha(r[None]) for r in normalized],
            tokens_sha256=tensor_sha(tokens), K_sha256=tensor_sha(K), V_sha256=tensor_sha(V),
            mean_sha256=tensor_sha(self.e_branch.mean), group_rms_sha256=tensor_sha(self.e_branch.group_rms),
            token_shape=list(tokens.shape), K_shape=list(K.shape), V_shape=list(V.shape),
            branch_enabled_for_sampling=branch_on,
            snapshot_is_not_a_claim_of_every_step_query_or_attention_equality=True)

        def observe(module, args, kwargs):
            context = kwargs['context']
            require(args[0].shape == (2, 9, 64, 64) and context.shape == (2, 77, 1024)
                    and torch.equal(context, context_expected)
                    and torch.equal(args[0][:, 4:], concat_expected)
                    and args[1][0] == args[1][1], 'Actual CFG rows/text/B/timestep differ')
            self.text_trace.append(dict(ordinal=len(self.text_trace), timestep=int(args[1][0]),
                actual_context_shape=list(context.shape), CFG_batch_order=['unconditional_empty', 'positive_generic'],
                unconditional_embedding_sha256=tensor_sha(context[:1]),
                positive_embedding_sha256=tensor_sha(context[1:]),
                actual_B_concat_matches_both_halves=True, actual_context_matches_cached=True,
                continuous_E_enabled=branch_on, E_both_rows_identical=True,
                E63_sha256=tensor_sha(E), E_CFG_rows_sha256=tensor_sha(E_rows),
                CFG_delta_formula='4*delta_c-3*delta_uc; same E does not imply cancellation'))

        handle = self.model.model.diffusion_model.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            with torch.no_grad(), self.e_branch.bind(E_rows, enabled=branch_on, trace=self.E_trace):
                initial = self.model.q_sample(prepared['B_latent'], torch.tensor([999], device=self.empty.device))
                initial_sha = tensor_sha(initial)
                latent, _ = self.sampler.sample(45, 1, [4, 64, 64], c, verbose=False,
                    eta=1., unconditional_guidance_scale=4., unconditional_conditioning=uc,
                    x_T=initial, _t=1000, log_every_t=1, image=prepared['B'], target_image=prepared['B'],
                    sim_weight=0., dissim_weight=0., optim_weight=0.)
            require(len(self.trace) == len(self.text_trace) == 46
                    and len(self.E_trace) == (46 if branch_on else 0)
                    and bool(torch.isfinite(latent).all()), 'Finite native 46-step diagnostic required')
            if branch_on:
                require(all(r['query_shape'] == [2, 64, 1280] and r['E_shape'] == [2, 63]
                            and r['text_shape'] == [2, 77, 1024]
                            and r['actual_captured_E_sha256'] == tensor_sha(E_rows)
                            and r['actual_captured_E_row_sha256'] == [tensor_sha(E),tensor_sha(E)]
                            and r['actual_E_rows_identical'] is True for r in self.E_trace),
                        'Actual middle runtime dimensions differ from the reviewed interface')
            return latent, initial_sha, self.trace
        finally:
            handle.remove()
