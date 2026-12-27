"""Finite TRAIN4 continuous-E learnability diagnostic; CPU inspect default.

An independent new G-owned sidebranch starts at the same original G0. This
entry never imports an old training objective or loads a failed checkpoint.
Only root may execute real GPU preflight/train after reviewing frozen pins.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

from .common import ROOT, BASE_SHA, binding, read_bound, require, save_new, sha
from .runtime import tensor_sha
from .training_contract import scope_path, validate_manifest
from .train import objective_inputs, cpu_tree
from .e_sideprobe_runtime import PROMPT, Runtime

PLAN_SCHEMA = 'bcanvas_E_sideprobe_finite_trial_v2'
CHECKPOINT_SCHEMA = 'bcanvas_E_sideprobe_checkpoint_v2'
PREFLIGHT_SCHEMA = 'bcanvas_E_sideprobe_real_preflight_v2'
TERMINAL_SCHEMA = 'bcanvas_E_sideprobe_terminal_v2'
SOURCE_SHA = '3dd27affcd5c0b1ef8f3a7cacd6df2a2333048ab1ec68d90d549496c2b8ba200'
IDS = ('LP32_013', 'LP32_005', 'LP32_003', 'LP32_021')
RECIPE = dict(initialization='same_clean_original_SD2_G0', parent_checkpoint=None,
    parent_updates=0, seed=20261030, precision='FP32', fixed_distinct_train_A=4,
    cycles=10, text_states=['uc', 'c'], microbatch_condition_rows=1,
    microsteps=80, accumulation_steps=4, actual_optimizer_updates=20,
    unique_teachers_per_update=2, condition_rows_per_update=4,
    learning_rate=1e-3, optimizer='AdamW', betas=[.9, .999], adam_epsilon=1e-8,
    weight_decay=0., gradient_clip_norm=1., warmup=False, learning_rate_schedule=False,
    epsilon_region='R=H64+W64; each micro sum(R*(prediction-noise)^2)/(4*sum(R)); accumulated /4',
    G0_anchor_weight=0., decoded_E_loss=False, identity_loss=False,
    paired_uc_c_same_teacher_same_noisy_state_timestep=True,
    paired_uc_c_adjacent_within_same_optimizer_update=True,
    timestep_min=0, timestep_max_inclusive=999,
    fixed_budget_engineering_learnability_only=True, optimal_learning_rate_claimed=False,
    automatic_extension=False, automatic_hyperparameter_search=False)
STUDENT_PROTOCOL = dict(schema='bcanvas_E_sideprobe_student_v1',
    base_checkpoint_sha256=BASE_SHA, frozen_original_G0=True, frozen_E=True,
    frozen_OpenCLIP_VAE_parser=True, LoRA_installed=False, LoRA_trained=False,
    trainable_tensor_count=8, trainable_parameter_count=155648,
    branch='middle_block.1.transformer_blocks.0.attn2 parallel E attention residual',
    source_E='detached expression51/rotation9/geometry3; no A RGB/latent to G',
    E_tokens='group-specific Linear(d,2048) with bias; each group two tokens1024; total6',
    E_normalization='frozen formal TRAIN26 coordinate means and 3 positive centered group RMS; no clip/no coordinate std',
    E_attention='reuse frozen native Q/K/V; independent 6-token softmax; original77 text softmax unchanged',
    E_output='1280->8 random A->1280 zero B; bias-free; scale1',
    initial_prediction='exact same native G0; zero output retains backward gradients',
    native_text= PROMPT, unconditional_text='',
    E_CFG_semantics='same detached E on both uc,c rows; both text states trained separately',
    CFG_delta='4*delta_c-3*delta_uc; no cancellation/amplification guarantee',
    B='same exact original B01 local concat and q999 initialization',
    H_W_loss_only=True, target='original qualified Xprime latent; no new VAE encode',
    checkpoint_E='explicit E tensor input to nonreentrant middle checkpoint',
    generalization_claimed=False, privacy_certification_claimed=False)
SAMPLING_PROTOCOL = dict(schema='bcanvas_E_sideprobe_sampling_v1',
    seeds=[20261030, 20261031], CFG=4., unconditional_text='', positive_text=PROMPT,
    requested_DDIM_steps=45, actual_DDIM_steps=46, eta=1., external_guidance='off',
    original_local_B=True, same_initial_and_all46_noises=True,
    unique_C_per_seed=5, maximum_unique_C=10, shared_G0_per_seed=1,
    Gtheta_E_per_seed=list(IDS), source='TRAIN4 with second noise; not holdout',
    no_replacements=True, no_automatic_followup=True)


def code_bindings():
    names = ('e_sideprobe_branch.py', 'e_sideprobe_runtime.py', 'e_sideprobe_train_v2.py',
             'runtime.py', 'common.py', 'training_contract.py', 'train.py', 'generate_lp_official.py')
    paths = [Path(__file__).with_name(name) for name in names]
    paths += [ROOT / name for name in ('course/ab_condition_v1/train_preflight.py',
        'course/diffusion_sft_v1/resource.py', 'course/official_ab_audit_v1/memory.py',
        'third_party/Face-Anonymization/ldm/modules/attention.py',
        'third_party/Face-Anonymization/ldm/modules/encoders/modules.py',
        'third_party/Face-Anonymization/ldm/modules/diffusionmodules/openaimodel.py',
        'third_party/Face-Anonymization/ldm/models/diffusion/ddim.py',
        'third_party/Face-Anonymization/ldm/models/diffusion/ddpm.py',
        'third_party/Face-Anonymization/configs/stable-diffusion/v2-inpainting-inference.yaml')]
    return {str(p.relative_to(ROOT)).replace('\\', '/'): binding(p) for p in paths}


def derive(sample_id, role, index=0):
    value = f'E_sideprobe|{RECIPE["seed"]}|{sample_id}|{role}|{index}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], 'big') & 0x7fffffff


def schedule_for():
    schedule = []
    rng = random.Random(RECIPE['seed'])
    for cycle in range(1, 11):
        order = list(range(4)); rng.shuffle(order)
        states = ('uc', 'c') if cycle % 2 else ('c', 'uc')
        for index in order:
            for state in states:
                schedule.append(dict(cycle=cycle, cache_index=index, text_state=state,
                    microstep=len(schedule)+1, objective_seed=derive(IDS[index], 'objective', cycle)))
    require(len(schedule) == 80, 'Fixed80 microsteps required')
    for start in range(0, 80, 2):
        a, b = schedule[start:start+2]
        require(a['cache_index'] == b['cache_index'] and a['objective_seed'] == b['objective_seed']
                and {a['text_state'], b['text_state']} == {'uc', 'c'}, 'Pair split or changed state')
        require(start//4 == (start+1)//4, 'uc/c pair crosses optimizer update')
    return schedule


def validate_inputs(source_ref):
    import torch
    source = read_bound(source_ref)
    require(source_ref['sha256'] == SOURCE_SHA and source.get('schema') == 'bcanvas_E_sideprobe_CPU_source_binding_v1'
            and source['selected_candidate_ids'] == list(IDS) and source['all_four_exact_same_B']
            and source['CUDA_initialized'] is False and source['new_E_forward'] is False,
            'Bind the actual CPU source audit, not a synthetic replacement')
    manifest, audit = validate_manifest(source['teacher_manifest'])
    require(len(manifest['records']) == 26, 'Complete original qualified TRAIN26 required')
    coarse = read_bound(source['coarse_provenance'])
    require(sha(source['head_cache']['path']) == source['head_cache']['sha256'], 'Exact original teacher cache changed')
    heads = torch.load(source['head_cache']['path'], map_location='cpu', weights_only=True)
    terminal = read_bound(source['head_terminal'])
    require(terminal['completed'] is True and terminal['cache'] == source['head_cache']
            and heads['schema'] == 'teacher_wholehead_union_candidate_cache_v1'
            and len(heads['cached']) == len(heads['H64']) == len(heads['W64']) == 26,
            'Original completed all26 latent/H/W cache required')
    values = []
    for mr, cr, normref, cached in zip(manifest['records'], coarse['records'],
                                      source['normalization']['source_refs'], heads['cached']):
        require(mr['candidate_id'] == cr['candidate_id'] == normref['candidate_id'] == cached['candidate_id']
                and mr['sample_id'] == cr['sample_id'] == normref['sample_id']
                and mr['split'] == 'train', 'TRAIN26 normalizer membership changed')
        a = read_bound(normref['A_features'])
        require(cr['A_features'] == normref['A_features'] and a['motion_only'] == normref['motion_only']
                and sha(a['motion_only']['path']) == a['motion_only']['sha256'], 'Frozen course E cache changed')
        state = torch.load(a['motion_only']['path'], map_location='cpu', weights_only=True)
        E = state['E63']
        require(E.shape == (1, 63) and E.dtype == torch.float32 and bool(torch.isfinite(E).all())
                and tensor_sha(E) == tensor_sha(cached['E63']) == normref['E63_sha256'] == a['E63_sha256']
                and torch.equal(E, torch.cat((state['expression'], state['rotation'].flatten(1), state['geometry']), 1)),
                'Actual original 51/9/3 E bytes differ')
        values.append(E[0].double())
    X = torch.stack(values); mean = X.mean(0); centered = X-mean
    rms = torch.stack([centered[:, a:b].square().mean().sqrt() for a, b in ((0,51),(51,60),(60,63))])
    normal = source['normalization']
    require(normal['count'] == 26 and normal['mean_fp32'] == mean.float().tolist()
            and normal['per_coordinate_mean_float64'] == mean.tolist()
            and normal['group_rms_float64'] == rms.tolist()
            and normal['group_rms_fp32'] == rms.float().tolist()
            and normal['clipping'] is False and normal['per_coordinate_std_normalization'] is False
            and normal['validation_or_test_used'] is False, 'Exact fixed TRAIN26 normalization differs')
    review = read_bound(source['root_four_teacher_review'])
    require(review.get('schema') == 'bcanvas_E_sideprobe_teacher_root_review_v1'
            and review.get('frozen') is True and review.get('reviewer_kind') == 'AI'
            and review.get('actual_native_images_reviewed') == 8
            and [r['candidate_id'] for r in review['candidates']] == list(IDS)
            and all(r['accepted_for_bounded_training_learnability_probe'] and r['actual_A_and_Xprime_native_viewed']
                    for r in review['candidates']), 'Actual root TRAIN4 native teacher review required')
    rows = source['records']
    require([r['candidate_id'] for r in rows] == list(IDS), 'Exact four source order required')
    for row, rr in zip(rows, review['candidates']):
        mr = manifest['records'][row['manifest_index']]; cache = heads['cached'][row['manifest_index']]
        require(mr['candidate_id'] == row['candidate_id'] == rr['candidate_id'] and row['b_id'] == 'B01'
                and mr['teacher'] == row['teacher'] and rr['input_refs']['Xprime.png']['sha256'] == row['teacher']['sha256']
                and rr['input_refs']['A_original.png']['sha256'] == row['A']['sha256'], 'Selected A/Xprime review differs')
        for reference in (row['A'], row['teacher'], row['A_features'], row['motion_only'], row['B_canvas'],
                          row['B_input'], row['B_condition'], row['candidate_receipt'],
                          row['original_root_teacher_review'], row['original_independent_teacher_review']):
            require(sha(reference['path']) == reference['sha256'], 'Selected input reference changed')
        require(row['tensor_sha256'] == {k:tensor_sha(cache[k]) for k in ('teacher_latent', 'E63', 'B_concat')}
                and tensor_sha(heads['H64'][row['manifest_index']]) == row['H64_sha256']
                and tensor_sha(heads['W64'][row['manifest_index']]) == row['W64_sha256'], 'Original selected latent/E/B/HW bytes changed')
    require(len({json.dumps(r['B_canvas'], sort_keys=True) for r in rows}) == 1
            and len({r['tensor_sha256']['B_concat'] for r in rows}) == 1, 'All four require identical original B01')
    return source, manifest, audit


def expected_plan(source_ref):
    source, manifest, audit = validate_inputs(source_ref)
    return dict(schema=PLAN_SCHEMA, frozen=True, source_audit=source_ref,
        teacher_manifest=source['teacher_manifest'], head_cache=source['head_cache'], head_terminal=source['head_terminal'],
        root_four_teacher_review=source['root_four_teacher_review'], normalization=source['normalization'],
        selected_sources=source['records'], source_teacher_limitations=source['teacher_limitations'],
        excluded_noisy_teacher_reasons=source['not_selected'], code=code_bindings(), recipe=RECIPE,
        student_training_protocol=STUDENT_PROTOCOL, sampling_protocol=SAMPLING_PROTOCOL,
        schedule=schedule_for(), real_zero_update_preflight_required=True, no_GPU_authorized_by_inspect=True,
        no_generalization_or_privacy_claim=True, no_automatic_extension=True), manifest


def validate_trial_plan(reference):
    plan = read_bound(reference)
    require(plan.get('schema') == PLAN_SCHEMA and plan.get('frozen') is True, 'Independent sideprobe schema required')
    expected, manifest = expected_plan(plan['source_audit'])
    require(plan == expected, 'Frozen plan/code/source/schedule changed')
    return plan, manifest, plan['selected_sources']


def install_branch(runtime, normalization):
    from course.ab_condition_v1.train_preflight import install_unet_nonreentrant_checkpointing
    from .e_sideprobe_branch import install
    unet = runtime.model.model.diffusion_model
    runtime.training_checkpointing = install_unet_nonreentrant_checkpointing(unet)
    runtime.e_branch, named = install(unet, normalization, seed=RECIPE['seed'])
    runtime.model.eval()
    require(runtime.model.parameterization == 'eps' and runtime.model.num_timesteps == 1000,
            'Original epsilon model and 1000-step schedule required')
    assert_frozen(runtime, named)
    return named


def assert_frozen(runtime, named):
    runtime.check_frozen()
    require(len(named) == 8 and sum(p.numel() for p in named.values()) == 155648
            and {id(p) for p in runtime.model.parameters() if p.requires_grad} == {id(p) for p in named.values()},
            'Only the eight new sidebranch tensors may train')
    require(all(not m.training for parent in (runtime.model, runtime.attributes, runtime.parser) for m in parent.modules()),
            'Forward modules must retain eval behavior')


def fingerprint_tensor_sha(value):
    """Hash frozen scalar/ND bytes; preserve the original dtype/shape header.

    The failed v1 entry called the older runtime helper on scalar frozen
    tensors. Only this fingerprint boundary changes; cached E/latent hashes
    keep their existing helper and byte convention.
    """
    import torch
    flat = value.detach().cpu().contiguous().reshape(-1)
    header = str((str(value.dtype), tuple(value.shape))).encode()
    return hashlib.sha256(header + flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def frozen_fingerprint(runtime, named):
    allowed = {id(p) for p in named.values()}; digest = hashlib.sha256()
    for prefix, module in (('G0',runtime.model), ('E',runtime.attributes), ('parser',runtime.parser)):
        for name, value in list(module.named_parameters()) + list(module.named_buffers()):
            if id(value) not in allowed:
                require(not value.requires_grad and value.grad is None, 'Frozen tensor has gradient')
                digest.update((prefix+'.'+name+'|'+fingerprint_tensor_sha(value)).encode())
    return digest.hexdigest()


def cache_teachers(runtime, plan, out):
    torch = runtime.torch
    source = torch.load(plan['head_cache']['path'], map_location='cpu', weights_only=True)
    cache, receipts = [], []
    for row in plan['selected_sources']:
        i = row['manifest_index']; original = source['cached'][i]
        require(original['candidate_id'] == row['candidate_id'], 'Selected original cache order differs')
        entry = {k:original[k] for k in ('candidate_id','sample_id','teacher_latent','E63','B_concat')}
        entry.update(H64=source['H64'][i], W64=source['W64'][i],
            text_c=runtime.text_cache[PROMPT].detach().cpu(), text_uc=runtime.text_cache[''].detach().cpu(),
            prompt=PROMPT, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(), b_id='B01')
        require(all(not entry[k].requires_grad and entry[k].grad_fn is None and bool(torch.isfinite(entry[k]).all())
                    for k in ('teacher_latent','E63','B_concat','H64','W64','text_c','text_uc')),
                'Detached finite original teachers and native text required')
        require({k:tensor_sha(entry[k]) for k in row['tensor_sha256']} == row['tensor_sha256']
                and tensor_sha(entry['H64']) == row['H64_sha256']
                and tensor_sha(entry['W64']) == row['W64_sha256'], 'Retained original tensors changed')
        cache.append(entry)
        receipts.append(dict(candidate_id=row['candidate_id'], sample_id=row['sample_id'],
            selected_source=row, original_latent_E_B_exact=True, teacher_VAE_encodes=0,
            A_RGB_read=False, A_VAE_encodes=0, H_W_are_loss_only=True,
            text_c_sha256=tensor_sha(entry['text_c']), text_uc_sha256=tensor_sha(entry['text_uc']),
            fixed_generic_text_freshly_encoded=True, old_caption_embedding_used=False))
    path = Path(out)/'detached_TRAIN4_cache.pt'
    require(not path.exists(), 'Never overwrite a cache')
    torch.save(dict(schema='bcanvas_E_sideprobe_detached_TRAIN4_cache_v1', source=plan['head_cache'],
                    cached=cache, receipts=receipts), path)
    save_new(Path(out)/'teacher_cache_receipts.json', receipts)
    return cache


def condition(cached, device, text_state):
    require(text_state in ('uc','c'), 'Fixed two text states only')
    return dict(c_concat=[cached['B_concat'].to(device).detach()],
                c_crossattn=[cached['text_'+text_state].to(device).detach()])


def predict(runtime, cached, state, timestep, *, branch_on=True, text_state='c', E_override=None):
    torch = runtime.torch; device = state.device
    expected = condition(cached, device, text_state)
    E = cached['E63'] if E_override is None else E_override
    E = E.to(device).detach()
    audit = dict(text_state=text_state, branch_enabled=branch_on, actual_UNet_calls=0,
        E63_sha256=tensor_sha(E), text_sha256=tensor_sha(expected['c_crossattn'][0]),
        B_concat_sha256=tensor_sha(expected['c_concat'][0]), explicit_checkpoint_E=True)
    middle_trace = []
    def observe(module, args, kwargs):
        context = kwargs['context']
        require(args[0].shape == (1,9,64,64) and context.shape == (1,77,1024)
                and torch.equal(args[0][:,:4],state) and torch.equal(args[0][:,4:],expected['c_concat'][0])
                and torch.equal(context,expected['c_crossattn'][0]) and torch.equal(args[1],timestep),
                'Actual single-row noisy state/text/B/timestep differs')
        audit['actual_UNet_calls'] += 1
    handle = runtime.model.model.diffusion_model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with runtime.e_branch.bind(E, enabled=branch_on, trace=middle_trace):
            result = runtime.model.apply_model(state, timestep, expected)
    finally:
        handle.remove()
    require(audit['actual_UNet_calls'] == 1 and len(middle_trace) == int(branch_on), 'Actual forward/branch count differs')
    if branch_on:
        require(middle_trace[0]['query_shape'] == [1,64,1280]
                and middle_trace[0]['actual_captured_E_row_sha256'] == [tensor_sha(E)], 'Actual middle E/query differs')
    runtime.last_prediction_audit = dict(audit, middle_trace=middle_trace)
    return result


def region_loss(prediction, noise, H, W):
    import torch
    require(prediction.shape == noise.shape and prediction.ndim == 4 and prediction.shape[:2] == (1,4)
            and H.shape == W.shape == (1,1,64,64)
            and bool(torch.isfinite(H).all() and torch.isfinite(W).all())
            and bool((0<=W).all() and (W<=H).all() and (H<=1).all()), 'Loss-only nested H/W required')
    R = H+W
    require(float(R.sum()) >= 1., 'Nonempty loss region required')
    return ((prediction.float()-noise.float()).square()*R).sum()/(4*R.sum())


def objective(runtime, cached, seed, *, text_state):
    device = runtime.empty.device
    state, timestep, noise = objective_inputs(runtime, cached, seed, device)
    prediction = predict(runtime, cached, state, timestep, branch_on=True, text_state=text_state)
    loss = region_loss(prediction, noise, cached['H64'].to(device), cached['W64'].to(device))
    require(loss.requires_grad and bool(runtime.torch.isfinite(loss)), 'Finite differentiable real teacher supervision required')
    audit = dict(objective_seed=seed, text_state=text_state, timestep=int(timestep.item()),
        epsilon_MSE=float(loss.detach()), loss=float(loss.detach()), G0_anchor_weight=0.,
        state_sha256=tensor_sha(state), noise_sha256=tensor_sha(noise),
        **{k+'_sha256':tensor_sha(cached[k]) for k in ('teacher_latent','E63','B_concat','H64','W64')},
        actual_UNet=runtime.last_prediction_audit, denominator='4*sum(H+W), then /4 for accumulation')
    return loss, audit


def gradients(named):
    require(all(p.grad is not None and bool(p.grad.isfinite().all()) for p in named.values()), 'Missing/nonfinite sidebranch gradient')
    norms = {n:float(p.grad.detach().double().square().sum().sqrt()) for n,p in named.items()}
    require(sum(v*v for v in norms.values()) > 0, 'Xprime loss disconnected from branch')
    return dict(norm=sum(v*v for v in norms.values())**.5, per_tensor=norms,
                finite=True, nonzero_tensors=sum(v>0 for v in norms.values()))


def replay_probe(runtime, cached):
    device = runtime.empty.device
    state, timestep, noise = objective_inputs(runtime, cached, derive('final','replay'), device)
    predictions = {}
    with runtime.guard.work('E_sideprobe_final_replay'), runtime.torch.no_grad():
        for text in ('uc','c'):
            predictions[text] = dict(prediction=predict(runtime,cached,state,timestep,branch_on=True,text_state=text).cpu(),
                reference=predict(runtime,cached,state,timestep,branch_on=False,text_state=text).cpu())
    return dict(sample_id=cached['sample_id'], state=state.cpu(), timestep=timestep.cpu(), noise=noise.cpu(),
        conditions=predictions, **{k+'_sha256':tensor_sha(cached[k]) for k in ('teacher_latent','E63','B_concat','text_c','text_uc')})


def save_checkpoint(runtime, named, plan_ref, path, *, updates, microsteps, pending,
                    optimizer=None, preflight=False, final=False, replay=None):
    require(not Path(path).exists() and (not final or (updates==20 and microsteps==80 and pending==0 and replay is not None)),
            'New path and genuine completed fixed final scope required')
    state = dict(schema=CHECKPOINT_SCHEMA,trial_plan=plan_ref,base_checkpoint_sha256=BASE_SHA,
        recipe=RECIPE,student_training_protocol=STUDENT_PROTOCOL,sampling_protocol=SAMPLING_PROTOCOL,code=code_bindings(),
        producer_pid=os.getpid(),actual_updates=updates,microsteps=microsteps,accumulation_pending_microbatches=pending,
        trainable_state={n:p.detach().cpu().clone() for n,p in named.items()},
        pending_gradients={n:p.grad.detach().cpu().clone() for n,p in named.items() if p.grad is not None},
        optimizer=cpu_tree(optimizer.state_dict()) if optimizer is not None else None,
        preflight_only=preflight,final_checkpoint_eligible=final,replay_probe=cpu_tree(replay),
        fresh_process_reload_verified=False,quality_improvement_claimed=False)
    runtime.torch.save(state,path)
    reference = binding(path)
    save_new(str(path)+'.json',dict(checkpoint=reference,actual_updates=updates,microsteps=microsteps,
        preflight_only=preflight,final_checkpoint_eligible=final,trainable_hashes={n:tensor_sha(p) for n,p in named.items()}))
    return reference


def reload_trainables(runtime,named,checkpoint_ref,plan_ref):
    require(sha(checkpoint_ref['path'])==checkpoint_ref['sha256'], 'Checkpoint bytes changed')
    state = runtime.torch.load(checkpoint_ref['path'],map_location='cpu',weights_only=True)
    require(state.get('schema')==CHECKPOINT_SCHEMA and state.get('trial_plan')==plan_ref
            and state.get('base_checkpoint_sha256')==BASE_SHA and state.get('recipe')==RECIPE
            and state.get('code')==code_bindings() and state.get('student_training_protocol')==STUDENT_PROTOCOL
            and state.get('sampling_protocol')==SAMPLING_PROTOCOL and set(state['trainable_state'])==set(named),
            'Only the exact independent new sidebranch schema/scope may load')
    with runtime.torch.no_grad():
        for n,p in named.items():
            v = state['trainable_state'][n]
            require(v.shape==p.shape and v.dtype==p.dtype and bool(v.isfinite().all()), 'Invalid sidebranch tensor')
            p.copy_(v.to(p.device))
    require(all(tensor_sha(named[n])==tensor_sha(v) for n,v in state['trainable_state'].items()), 'Reload tensor bytes differ')
    return state


def verify_fresh_reload(runtime,named,cached,state,checkpoint_ref,terminal_ref,out):
    terminal = read_bound(terminal_ref)
    require(state['producer_pid']!=os.getpid() and state['final_checkpoint_eligible'] and not state['preflight_only']
            and terminal.get('schema')==TERMINAL_SCHEMA and terminal.get('completed') is True
            and terminal.get('mode')=='train' and terminal.get('final_checkpoint')==checkpoint_ref
            and terminal.get('trial_plan')==state['trial_plan'] and terminal.get('code')==code_bindings()
            and terminal.get('recipe')==RECIPE and terminal.get('actual_updates')==state['actual_updates']==20
            and terminal.get('microsteps')==state['microsteps']==80
            and terminal.get('accumulation_pending_microbatches')==state['accumulation_pending_microbatches']==0
            and terminal.get('producer_pid')==state['producer_pid']
            and terminal.get('frozen_G0_E_text_parser_bytes_exact') is True
            and terminal.get('changed_trainable_tensors')==8 and not any(k in terminal for k in ('error','cleanup_error')),
            'Need genuine completed current sidebranch20 final from a different process')
    replay=state['replay_probe']; device=runtime.empty.device
    require(replay['sample_id']==cached['sample_id'] and all(replay[k+'_sha256']==tensor_sha(cached[k])
            for k in ('teacher_latent','E63','B_concat','text_c','text_uc')), 'Fresh replay teacher/conditions differ')
    with runtime.guard.work('fresh_process_E_sideprobe_reload'),runtime.torch.no_grad():
        noisy=runtime.model.q_sample(cached['teacher_latent'].to(device),replay['timestep'].to(device),noise=replay['noise'].to(device))
        require(runtime.torch.equal(noisy.cpu(),replay['state']), 'Fresh replay noisy state differs')
        for text in ('uc','c'):
            for role,enabled in (('prediction',True),('reference',False)):
                value=predict(runtime,cached,noisy,replay['timestep'].to(device),branch_on=enabled,text_state=text)
                require(runtime.torch.equal(value.cpu(),replay['conditions'][text][role]), 'Fresh uc/c Gtheta/G0 prediction differs')
    assert_frozen(runtime,named)
    report=dict(schema='bcanvas_E_sideprobe_fresh_reload_v1',status='passed',trial_plan=state['trial_plan'],
        checkpoint=checkpoint_ref,training_terminal=terminal_ref,actual_training_updates=20,
        all_trainables_exact=True,Gtheta_prediction_exact=True,same_generic_G0_prediction_exact=True,
        both_uc_c_replayed=True,evaluation_optimizer_updates=0,quality_improvement_claimed=False)
    save_new(Path(out)/'fresh_reload_report.json',report)
    return report


def real_preflight(runtime,named,cache,plan_ref,out,before,raw_preinstall):
    torch=runtime.torch; cached=cache[0];device=runtime.empty.device
    state,timestep,noise=objective_inputs(runtime,cached,derive('preflight','objective'),device)
    hashes={n:tensor_sha(p) for n,p in named.items()}
    evidence=dict(schema='bcanvas_E_sideprobe_actual_preflight_tensors_v1',
        noisy_state=state.detach().cpu(),timestep=timestep.detach().cpu(),noise=noise.detach().cpu(),zero_predictions={})
    with runtime.guard.work('E_sideprobe_actual_zero_update_preflight'):
        actual_hidden={}
        def capture_hidden(module,args,output):actual_hidden['h']=output.detach().clone()
        handle=runtime.e_branch._block.norm2.register_forward_hook(capture_hidden)
        with torch.no_grad():
            try:
                for text in ('uc','c'):
                    raw=predict(runtime,cached,state,timestep,branch_on=False,text_state=text)
                    zero=predict(runtime,cached,state,timestep,branch_on=True,text_state=text)
                    swapped=predict(runtime,cached,state,timestep,branch_on=True,text_state=text,E_override=cache[1]['E63'])
                    require(torch.equal(raw.cpu(),raw_preinstall[text]) and torch.equal(raw,zero)
                            and torch.equal(raw,swapped), 'Zero terminal output must equal actual pre-install native G0')
                    evidence['zero_predictions'][text]=dict(raw_preinstall=raw_preinstall[text],
                        raw_postinstall=raw.cpu(),zero_branch=zero.cpu(),swapped_E_zero_branch=swapped.cpu())
            finally:handle.remove()
        loss,audit=objective(runtime,cached,derive('preflight','objective'),text_state='c')
        # Binding has already exited here: actual checkpoint backward must still have E.
        loss.backward(); first=gradients(named)
        evidence['first_step_gradients']={n:p.grad.detach().cpu().clone() for n,p in named.items()}
        require(first['per_tensor']['e_side.lowrank_B.weight']>0
                and all(value==0 for name,value in first['per_tensor'].items() if name!='e_side.lowrank_B.weight'),
                'Zero B should transmit first-step gradient only to terminal B')
        for p in named.values(): p.grad=None
        snapshot={n:p.detach().clone() for n,p in named.items()}
        try:
            generator=torch.Generator(device='cpu').manual_seed(derive('fixture','nonzero_B'))
            with torch.no_grad():
                value=torch.randn(runtime.e_branch.lowrank_B.weight.shape,generator=generator)*1e-3
                runtime.e_branch.lowrank_B.weight.copy_(value.to(device))
            fixture_loss,_=objective(runtime,cached,derive('preflight','objective'),text_state='c')
            fixture_loss.backward(); upstream=gradients(named)
            evidence['nonzero_B_fixture_gradients']={n:p.grad.detach().cpu().clone() for n,p in named.items()}
            require(all(v>0 for v in upstream['per_tensor'].values()), 'Nonzero B fixture must connect all upstream tensors')
        finally:
            with torch.no_grad():
                for n,p in named.items():p.copy_(snapshot[n]);p.grad=None
        require(all(tensor_sha(p)==hashes[n] for n,p in named.items()), 'All fixture changes must be exactly restored')
        # Use the actual native middle norm2 output captured above, holding
        # state/text/B fixed while only the source E tensor changes.
        h=actual_hidden['h']
        require(h.shape==(1,64,1280), 'Actual captured middle shape differs')
        with torch.no_grad():
            _,a=runtime.e_branch.attention(h,cache[0]['E63'].to(device))
            _,b=runtime.e_branch.attention(h,cache[1]['E63'].to(device))
        evidence.update(actual_hidden=h.cpu(),E_original=cache[0]['E63'],E_swap=cache[1]['E63'],
            original_intermediates=[v.cpu() for v in a],swapped_intermediates=[v.cpu() for v in b])
        require(all(not torch.equal(x,y) for x,y in zip(a,b))
                and not torch.equal(a[3][:,:,0],a[3][:,:,1]), 'E must change tokens/K/V/attention with spatial queries')
        attention_audit=dict(E_change_changes_tokens_K_V_attention=True,
            spatial_query_changes_attention=True,token_shape=list(a[0].shape),
            K_shape=list(a[1].shape),V_shape=list(a[2].shape),attention_shape=list(a[3].shape),
            actual_middle_hidden_captured=True,hidden_sha256=tensor_sha(h),
            query_from_fixed_real_Xprime_noisy_state=True)
        ref=save_checkpoint(runtime,named,plan_ref,Path(out)/'zero_update_preflight.pt',
            updates=0,microsteps=0,pending=0,preflight=True)
        with torch.no_grad():
            for p in named.values():p.zero_()
        require(any(tensor_sha(named[n])!=v for n,v in hashes.items()), 'Clear fixture must change initialized tensors')
        reload_trainables(runtime,named,ref,plan_ref)
        with torch.no_grad():
            actual=predict(runtime,cached,state,timestep,branch_on=True,text_state='c')
            raw=predict(runtime,cached,state,timestep,branch_on=False,text_state='c')
        require(torch.equal(actual,raw) and all(tensor_sha(named[n])==v for n,v in hashes.items()),
                'Saved-cleared-reloaded branch must exactly restore G0')
        evidence.update(saved_cleared_reloaded_prediction=actual.cpu(),native_G0_after_reload=raw.cpu(),
            original_trainable_hashes=hashes,restored_trainable_hashes={n:tensor_sha(p) for n,p in named.items()})
        evidence_path=Path(out)/'actual_preflight_tensors.pt'
        require(not evidence_path.exists(),'Never overwrite actual preflight evidence')
        torch.save(evidence,evidence_path)
        assert_frozen(runtime,named)
        require(frozen_fingerprint(runtime,named)==before, 'Frozen base/E/text/parser changed')
    return dict(schema=PREFLIGHT_SCHEMA,status='passed',trial_plan=plan_ref,recipe=RECIPE,code=code_bindings(),
        actual_updates=0,optimizer_created=False,zero_output_equals_native_G0_both_text_states=True,
        zero_output_equals_actual_preinstall_native_G0=True,
        E_swap_zero_output_equals_G0=True,first_step_gradients=first,nonzero_B_fixture_gradients=upstream,
        fixture_all_trainable_hashes_restored=True,saved_cleared_reloaded_exact=True,
        backward_after_E_binding_exit_passed=True,actual_middle_query_shape=[1,64,1280],
        actual_UNet=audit['actual_UNet'],attention_fixture=attention_audit,
        actual_tensor_evidence=binding(evidence_path),
        frozen_G0_E_text_parser_bytes_exact=True,checkpoint=ref,quality_improvement_claimed=False)


def validate_successful_preflight(reference,plan_ref):
    pre=read_bound(reference)
    require(pre.get('schema')==PREFLIGHT_SCHEMA and pre.get('status')=='passed'
            and pre.get('trial_plan')==plan_ref and pre.get('code')==code_bindings()
            and pre.get('actual_updates')==0 and pre.get('fixture_all_trainable_hashes_restored') is True
            and pre.get('saved_cleared_reloaded_exact') is True and pre.get('frozen_G0_E_text_parser_bytes_exact') is True,
            'Actual current zero-update GPU preflight must have passed')
    terminal_ref=binding(Path(reference['path']).resolve().parent/'terminal_report.json')
    preterm=read_bound(terminal_ref)
    require(preterm.get('schema')==TERMINAL_SCHEMA and preterm.get('completed') is True
            and preterm.get('mode')=='preflight' and preterm.get('trial_plan')==plan_ref
            and preterm.get('code')==code_bindings() and preterm.get('recipe')==RECIPE
            and preterm.get('actual_updates')==preterm.get('microsteps')==0
            and preterm.get('frozen_G0_E_text_parser_bytes_exact') is True
            and preterm.get('preflight_report')==reference
            and not any(k in preterm for k in ('error','cleanup_error')),
            'Preflight must actually terminate successfully, including cleanup')
    return terminal_ref


def run(args,plan_ref,plan):
    require(args.execute and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
            and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True',
            'Root explicit GPU0 original guard/determinism environment required')
    preflight_terminal_ref=None
    if args.mode=='train':
        require(args.preflight and args.preflight_sha256, 'Actual real preflight receipt required before training')
        preflight_terminal_ref=validate_successful_preflight(
            dict(path=str(Path(args.preflight).resolve()),sha256=args.preflight_sha256),plan_ref)
    out=scope_path(args.out);out.mkdir(parents=True,exist_ok=False)
    save_new(out/'execution_plan.json',dict(trial_plan=plan_ref,successful_preflight_terminal=preflight_terminal_ref,**plan))
    terminal=dict(schema=TERMINAL_SCHEMA,trial_plan=plan_ref,recipe=RECIPE,code=code_bindings(),
        student_training_protocol=STUDENT_PROTOCOL,sampling_protocol=SAMPLING_PROTOCOL,
        mode=args.mode,producer_pid=os.getpid(),completed=False,actual_updates=0,microsteps=0,
        accumulation_pending_microbatches=0,optimizer_steps_attempted=0,optimizer_step_in_progress=False,
        started_utc=datetime.now(timezone.utc).isoformat(),quality_improvement_claimed=False)
    terminal['successful_preflight_terminal']=preflight_terminal_ref
    runtime=None;optimizer=None;named={};started=time.monotonic()
    try:
        (out/'runtime').mkdir();runtime=Runtime(out/'runtime',Path(args.attributes_python))
        cache=cache_teachers(runtime,plan,out)
        raw_preinstall={}
        if args.mode=='preflight':
            with runtime.guard.work('raw_G0_before_sidebranch_install'),runtime.torch.no_grad():
                state,timestep,_=objective_inputs(runtime,cache[0],derive('preflight','objective'),runtime.empty.device)
                for text in ('uc','c'):
                    raw_preinstall[text]=runtime.model.apply_model(state,timestep,condition(cache[0],state.device,text)).cpu()
        named=install_branch(runtime,plan['normalization']);before=frozen_fingerprint(runtime,named)
        initial={n:tensor_sha(p) for n,p in named.items()}
        save_new(out/'training_scope.json',dict(trainable_names=list(named),trainable_tensor_count=8,
            trainable_parameter_count=155648,frozen_fingerprint=before,checkpointing=runtime.training_checkpointing,
            clean_original_G0=True,old_LoRA_or_failed_checkpoint_loaded=False,recipe=RECIPE))
        if args.mode=='preflight':
            save_new(out/'preflight_report.json',real_preflight(runtime,named,cache,plan_ref,out,before,raw_preinstall))
            terminal['preflight_report']=binding(out/'preflight_report.json')
            terminal['completed']=True
        else:
            torch=runtime.torch
            optimizer=torch.optim.AdamW(list(named.values()),lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=0.)
            optimizer.zero_grad(set_to_none=True);last_pair=None
            for item in schedule_for():
                entry=cache[item['cache_index']]; grad=None
                with runtime.guard.work('E_sideprobe_micro_%03d'%item['microstep']):
                    loss,audit=objective(runtime,entry,item['objective_seed'],text_state=item['text_state'])
                    if item['microstep']%2:
                        last_pair={k:audit[k] for k in ('state_sha256','noise_sha256','timestep','E63_sha256','B_concat_sha256')}
                    else:
                        require(last_pair=={k:audit[k] for k in last_pair}, 'Actual uc/c pair state/noise/t/E/B differs')
                    (loss/4).backward();terminal['microsteps']+=1
                    pending=terminal['microsteps']%4;terminal['accumulation_pending_microbatches']=pending
                    assert_frozen(runtime,named)
                    if pending==0:
                        grad=gradients(named)
                        grad['preclip_total_norm']=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
                        terminal['optimizer_steps_attempted']+=1;terminal['optimizer_step_in_progress']=True
                        optimizer.step();terminal['actual_updates']+=1;terminal['optimizer_step_in_progress']=False
                        require(all(bool(p.isfinite().all()) for p in named.values()), 'Optimizer made nonfinite branch')
                        optimizer.zero_grad(set_to_none=True)
                    row=dict(**item,sample_id=entry['sample_id'],candidate_id=entry['candidate_id'],
                        actual_updates=terminal['actual_updates'],accumulation_pending=pending,gradients=grad,
                        objective=audit,gradient_accumulation_loss_scale=.25)
                    with (out/'training_log.jsonl').open('a',encoding='utf8') as stream:
                        stream.write(json.dumps(row,allow_nan=False)+'\n')
                print(dict(microstep=terminal['microsteps'],updates=terminal['actual_updates'],sample=entry['sample_id'],
                           text=item['text_state'],epsilon=audit['epsilon_MSE']),flush=True)
            require(terminal['actual_updates']==20 and terminal['microsteps']==80
                    and terminal['accumulation_pending_microbatches']==0, 'Fixed budget not complete')
            terminal['changed_trainable_tensors']=sum(tensor_sha(p)!=initial[n] for n,p in named.items())
            require(terminal['changed_trainable_tensors']==8,'All eight new tensors must actually change by final')
            replay=replay_probe(runtime,cache[0])
            terminal['final_checkpoint']=save_checkpoint(runtime,named,plan_ref,out/'final.pt',updates=20,
                microsteps=80,pending=0,optimizer=optimizer,final=True,replay=replay)
            terminal['completed']=True
        assert_frozen(runtime,named)
        require(frozen_fingerprint(runtime,named)==before,'Frozen base/E/text/parser bytes changed')
        terminal['frozen_G0_E_text_parser_bytes_exact']=True
    except BaseException as error:
        terminal.update(completed=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        if runtime is not None and named and terminal['actual_updates']>0:
            try:
                terminal['failure_checkpoint']=save_checkpoint(runtime,named,plan_ref,out/'failed_scope.pt',
                    updates=terminal['actual_updates'],microsteps=terminal['microsteps'],
                    pending=terminal['accumulation_pending_microbatches'],optimizer=optimizer)
            except BaseException as cp_error:terminal['failure_checkpoint_error']=str(cp_error)
    finally:
        if runtime is not None:
            try:runtime.close()
            except BaseException as error:terminal.update(completed=False,cleanup_error=str(error))
        terminal.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_new(out/'terminal_report.json',terminal)
    print(json.dumps({k:terminal[k] for k in ('completed','mode','actual_updates','microsteps')},ensure_ascii=False))
    raise SystemExit(0 if terminal['completed'] else 1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source-audit','trial-plan','preflight'):
        parser.add_argument('--'+name);parser.add_argument('--'+name+'-sha256')
    parser.add_argument('--freeze-plan-out');parser.add_argument('--out')
    parser.add_argument('--mode',choices=('preflight','train'),default='preflight')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--attributes-python',default=str(ROOT/'.envs/attributes/bin/python'))
    args=parser.parse_args()
    if not args.execute:os.environ['CUDA_VISIBLE_DEVICES']=''
    require(args.source_audit and args.source_audit_sha256,'Exact actual source audit required')
    source_ref=dict(path=str(Path(args.source_audit).resolve()),sha256=args.source_audit_sha256)
    plan,_=expected_plan(source_ref);plan_ref=None
    if args.trial_plan:
        plan_ref=dict(path=str(Path(args.trial_plan).resolve()),sha256=args.trial_plan_sha256)
        require(read_bound(plan_ref)==plan,'Frozen reviewed trial plan changed')
    if not args.execute:
        result=dict(schema='bcanvas_E_sideprobe_CPU_inspection_v1',inspected=True,GPU_used=False,
            models_loaded=False,actual_training_updates=0,preflight_executed=False,training_executed=False,
            qualified_teacher_count=4,normalization_source_count=26,condition_microsteps=80,updates_planned=20,
            trainable_parameter_count=155648,no_generalization_claim=True,source_audit=source_ref)
        if args.freeze_plan_out:
            out=scope_path(args.freeze_plan_out);out.mkdir(parents=True,exist_ok=False)
            save_new(out/'plan.json',plan);result['trial_plan']=binding(out/'plan.json')
            save_new(out/'CPU_inspection.json',result)
        print(json.dumps(result,ensure_ascii=False));return
    require(args.out and plan_ref,'Root execution requires exact frozen plan and exclusive out')
    run(args,plan_ref,plan)


if __name__=='__main__':main()
