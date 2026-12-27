"""Bounded B-canvas epsilon SFT. CPU inspect is the default; root executes GPU.

A enters a G-owned motion time-embedding branch, B supplies inpaint context,
and the actual dual-reviewed final C supplies the denoising target. This entry
does not generate, select or repair teachers and never loads an old adapter.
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

from .common import BASE_SHA, PROTOCOL, ROOT, binding, read_bound, require, save_new, sha
from .training_contract import (CHECKPOINT_SCHEMA, PREFLIGHT_SCHEMA, RECIPE,
    STUDENT_PROTOCOL, TERMINAL_SCHEMA, code_bindings, derive, schedule_for, scope_path,
    validate_manifest, make_optimizer_scope, validate_optimizer_scope)


def protocol_metadata(manifest_ref):
    manifest=read_bound(manifest_ref)
    return dict(teacher_generation_protocol=manifest['teacher_generation_protocol'],
                student_base_sampling_protocol=PROTOCOL,student_training_protocol=STUDENT_PROTOCOL)


def protocols_match(report,manifest_ref):
    return all(report.get(key)==value for key,value in protocol_metadata(manifest_ref).items())


def tensor_sha(value):
    import torch
    flat = value.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode()
                          + flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def cpu_tree(value):
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    if hasattr(value, "detach"): return value.detach().cpu().clone()
    return value


def install_trainables(runtime):
    from course.diffusion_sft_v1.lora import inject, trainable
    from course.ab_condition_v1.train_preflight import install_unet_nonreentrant_checkpointing
    from .conditioning import MotionTimeAdapter
    unet = runtime.model.model.diffusion_model
    projections = inject(unet, rank=RECIPE["rank"], alpha=RECIPE["alpha"], seed=RECIPE["seed"])
    dim = unet.time_embed[-1].out_features
    require(dim == 1280, "Original SD2 time embedding dimension differs")
    runtime.motion_adapter = MotionTimeAdapter(dim, initialization_seed=RECIPE["seed"]).to(
        device=runtime.empty.device, dtype=runtime.empty.dtype)
    runtime.motion_handle = runtime.motion_adapter.install(unet)
    runtime.motion_adapter.requires_grad_(True).eval()
    runtime.training_checkpointing = install_unet_nonreentrant_checkpointing(unet)
    runtime.model.eval()
    lora = trainable(runtime.model)
    require(len(projections) == 128 and len(lora) == 256, "Original rank4 attention LoRA scope differs")
    named = {"lora." + name: p for name, p in lora.items()}
    named.update({"motion_adapter." + name: p for name, p in runtime.motion_adapter.named_parameters()})
    require(len(named) == 260 and len({id(p) for p in named.values()}) == 260, "Trainable whitelist differs")
    require({id(p) for p in runtime.model.parameters() if p.requires_grad} == {id(p) for p in lora.values()},
            "Model trainables escape original LoRA whitelist")
    require(runtime.model.parameterization == "eps" and runtime.model.num_timesteps == 1000
            and abs(float(runtime.model.scale_factor) - .18215) < 1e-7, "G0 diffusion/VAE configuration differs")
    runtime.training_frozen_versions = [(p, p._version)
        for module in (runtime.model, runtime.attributes, runtime.parser)
        for p in module.parameters() if id(p) not in {id(q) for q in named.values()}]
    return named


def check_frozen(runtime, named):
    require(all(not p.requires_grad and p.grad is None and p._version == version
                for p, version in runtime.training_frozen_versions), "Frozen G0/E/parser parameter changed")
    require(all(not module.training for root in (runtime.model, runtime.attributes,
                runtime.parser, runtime.motion_adapter) for module in root.modules()),
            "All forward modules must retain evaluation behavior")
    allowed = {id(p) for p in named.values()}
    require({id(p) for module in (runtime.model, runtime.motion_adapter)
             for p in module.parameters() if p.requires_grad} == allowed, "Trainable scope changed")


def frozen_fingerprints(runtime, named):
    allowed = {id(p) for p in named.values()}
    digest = hashlib.sha256()
    for prefix, module in (("G0", runtime.model), ("E", runtime.attributes), ("parser", runtime.parser)):
        for name, p in module.named_parameters():
            if id(p) not in allowed:
                require(not p.requires_grad and p.grad is None, "Unlisted gradient")
                digest.update((prefix + "." + name + "|" + tensor_sha(p)).encode())
        for name, value in module.named_buffers():
            digest.update((prefix + ".buffer." + name + "|" + tensor_sha(value)).encode())
    return dict(frozen_G0_E_parser_sha256=digest.hexdigest(),
                motion_fixed_buffers={name: tensor_sha(v) for name, v in runtime.motion_adapter.named_buffers()})


def gradients(named):
    result = {}
    for group, prefix in (("lora", "lora."), ("motion_adapter", "motion_adapter.")):
        tensors = [p for name, p in named.items() if name.startswith(prefix)]
        require(tensors and all(p.grad is not None and bool(p.grad.isfinite().all()) for p in tensors),
                "Missing/nonfinite " + group + " gradients")
        norm = sum(float(p.grad.detach().double().square().sum()) for p in tensors) ** .5
        require(norm > 0, "Real Xprime loss is disconnected from " + group)
        result[group] = dict(norm=norm, finite=True, tensor_count=len(tensors),
                            nonzero_tensors=sum(bool(p.grad.detach().count_nonzero()) for p in tensors))
    return result


def cache_teachers(runtime, records, out):
    torch = runtime.torch
    cached, receipts = [], []
    for index, record in enumerate(records):
        prepared = runtime.prepare_case(record["Arow"], record["Brow"], Path(out) / ("case_%03d" % index))
        original = read_bound(read_bound(record["candidate_receipt"])["prepared"])
        require(tensor_sha(prepared["E63"]) == original["A_motion_E63_sha256"]
                and tensor_sha(prepared["B_concat"]) == original["B_condition_sha256"],
                "Training must reproduce the teacher's A motion and B canvas context")
        require(sha(record["teacher"]["path"]) == record["teacher"]["sha256"], "Xprime changed after inspection")
        encoding_seed = derive(record["sample_id"], "Xprime_VAE")
        with runtime.guard.work("cache_actual_Xprime_%03d" % index), torch.no_grad():
            runtime.seed(encoding_seed)
            pixels = runtime.rgb(record["teacher"]["path"])
            target = runtime.model.get_first_stage_encoding(runtime.model.encode_first_stage(pixels * 2 - 1)).detach()
        entry = dict(sample_id=record["sample_id"], teacher_latent=target.cpu(),
                     E63=prepared["E63"].detach().cpu(), B_concat=prepared["B_concat"].detach().cpu(),
                     empty_text=runtime.empty.detach().cpu())
        require(tuple(target.shape) == (1, 4, 64, 64) and tuple(entry["E63"].shape) == (1, 63)
                and tuple(entry["B_concat"].shape) == (1, 5, 64, 64)
                and all(bool(torch.isfinite(entry[k]).all()) and not entry[k].requires_grad
                        for k in ("teacher_latent", "E63", "B_concat", "empty_text")), "Invalid detached cache")
        cached.append(entry)
        receipts.append(dict(sample_id=record["sample_id"], b_id=record["Brow"]["b_id"], teacher=record["teacher"],
            candidate_receipt=record["candidate_receipt"], original_candidate_prepared=read_bound(record["candidate_receipt"])["prepared"],
            training_prepared=binding(prepared["directory"] / "prepared.json"), encoding_seed=encoding_seed,
            teacher_latent_sha256=tensor_sha(target), E63_sha256=tensor_sha(entry["E63"]),
            B_concat_sha256=tensor_sha(entry["B_concat"]), B_latent_sha256=tensor_sha(prepared["B_latent"]),
            empty_text_sha256=tensor_sha(entry["empty_text"]), target_VAE_encodes=1,
            target_pixel_preprocessing="none; bound actual RGB512 C", A_RGB_context_used=False,
            A_VAE_encoded=False, condition_target_is_Xprime=False, decoded_loss=False))
    save_new(Path(out) / "teacher_cache_receipts.json", receipts)
    return cached


def condition(cached, device):
    return dict(c_concat=[cached["B_concat"].to(device).detach()],
                c_crossattn=[cached["empty_text"].to(device).detach()])


def predict(runtime, cached, state, timestep, *, lora_on, motion_on, enabled_fn=None):
    if enabled_fn is None:
        from course.diffusion_sft_v1.lora import enabled as enabled_fn
    e63 = cached["E63"].to(state.device).detach()
    with enabled_fn(runtime.model, lora_on), runtime.motion_adapter.condition(e63, enabled=motion_on):
        return runtime.model.apply_model(state, timestep, condition(cached, state.device))


def objective_inputs(runtime, cached, objective_seed, device):
    torch = runtime.torch
    generator = torch.Generator(device="cpu").manual_seed(objective_seed)
    target = cached["teacher_latent"].to(device).detach()
    timestep = torch.randint(0, 1000, (1,), generator=generator, dtype=torch.long).to(device)
    noise = torch.randn(target.shape, generator=generator, dtype=torch.float32).to(device)
    with torch.no_grad(): state = runtime.model.q_sample(x_start=target, t=timestep, noise=noise).detach()
    return state, timestep, noise


def objective(runtime, cached, objective_seed, enabled_fn=None):
    torch = runtime.torch
    device = next(runtime.motion_adapter.parameters()).device
    state, timestep, noise = objective_inputs(runtime, cached, objective_seed, device)
    with torch.no_grad():
        reference = predict(runtime, cached, state, timestep, lora_on=False, motion_on=False,
                            enabled_fn=enabled_fn).detach()
    prediction = predict(runtime, cached, state, timestep, lora_on=True, motion_on=True, enabled_fn=enabled_fn)
    epsilon = torch.nn.functional.mse_loss(prediction.float(), noise.float())
    anchor = torch.nn.functional.mse_loss(prediction.float(), reference.float())
    loss = epsilon + RECIPE["G0_prediction_MSE_weight"] * anchor
    require(loss.requires_grad and bool(torch.isfinite(loss)) and float(epsilon.detach()) > 0,
            "Finite differentiable real-Xprime epsilon supervision required")
    audit = dict(objective_seed=objective_seed, timestep=int(timestep.item()), epsilon_MSE=float(epsilon.detach()),
        G0_prediction_MSE=float(anchor.detach()), weighted_total=float(loss.detach()),
        noise_sha256=tensor_sha(noise), noisy_state_sha256=tensor_sha(state),
        teacher_latent_sha256=tensor_sha(cached["teacher_latent"]), E63_sha256=tensor_sha(cached["E63"]),
        B_concat_sha256=tensor_sha(cached["B_concat"]), empty_text_sha256=tensor_sha(cached["empty_text"]),
        G0_reference_LoRA_off=True, G0_reference_motion_adapter_off=True,
        same_state_timestep_B_context_for_reference=True, E_enters_UNet_time_embed=True,
        external_guidance_in_loss=False)
    probe = dict(state=state.detach().cpu(), timestep=timestep.detach().cpu(), noise=noise.detach().cpu(),
                 prediction=prediction.detach().cpu(), reference=reference.detach().cpu())
    return loss, audit, probe


def training_record(item, *, sample_id, updates, pending, gradient_report, audit):
    require(set(item) & set(audit) == {"objective_seed"}
            and item["objective_seed"] == audit["objective_seed"], "Schedule/objective seed collision or mismatch")
    fixed = dict(sample_id=sample_id, actual_updates=updates,
                 accumulation_pending=pending, gradients=gradient_report)
    require(not (set(fixed) & (set(item) | set(audit))), "Training log reserved fields collide")
    return {**item, **audit, **fixed}


def save_checkpoint(runtime, named, manifest_ref, path, *, epoch, updates, microsteps,
                    pending, optimizer=None, preflight=False, replay=None, final=False):
    require(not Path(path).exists(), "Never overwrite any checkpoint")
    require(not final or (updates > 0 and pending == 0 and replay is not None), "Final checkpoint needs complete updates and replay")
    state = dict(schema=CHECKPOINT_SCHEMA, base_checkpoint_sha256=BASE_SHA, manifest=manifest_ref,
        recipe=RECIPE, **protocol_metadata(manifest_ref),
        code=code_bindings(), producer_pid=os.getpid(),optimizer_scope=runtime.training_optimizer_scope,
        epoch=epoch, actual_updates=updates, microsteps=microsteps, accumulation_pending_microbatches=pending,
        trainable_state={name: p.detach().cpu().clone() for name, p in named.items()},
        motion_adapter_config=runtime.motion_adapter.configuration(),
        motion_adapter_state=cpu_tree(runtime.motion_adapter.state_dict()),
        pending_gradients={name: p.grad.detach().cpu().clone() for name, p in named.items() if p.grad is not None},
        optimizer=cpu_tree(optimizer.state_dict()) if optimizer is not None else None,
        preflight_only=preflight, final_checkpoint_eligible=final, replay_probe=cpu_tree(replay),
        fresh_process_reload_verified=False, validation_completed=False, quality_improvement_claimed=False)
    runtime.torch.save(state, path)
    ref = binding(path)
    save_new(str(path) + ".json", dict(checkpoint=ref, epoch=epoch, actual_updates=updates, microsteps=microsteps,
        accumulation_pending_microbatches=pending, preflight_only=preflight, final_checkpoint_eligible=final,
        trainable_hashes={name: tensor_sha(p) for name, p in named.items()},
        validation_completed=False, quality_improvement_claimed=False))
    return ref


def reload_trainables(runtime, named, checkpoint_ref, manifest_ref):
    torch = runtime.torch
    require(sha(checkpoint_ref["path"]) == checkpoint_ref["sha256"], "Checkpoint bytes changed")
    state = torch.load(checkpoint_ref["path"], map_location="cpu", weights_only=True)
    validate_optimizer_scope(state.get('optimizer_scope'),formal=state.get('preflight_only') is False)
    if hasattr(runtime,'training_optimizer_scope'):
        require(state.get('optimizer_scope')==runtime.training_optimizer_scope,'Reload optimizer group scope differs')
    require(state.get("schema") == CHECKPOINT_SCHEMA and state.get("base_checkpoint_sha256") == BASE_SHA
            and state.get("manifest") == manifest_ref and state.get("recipe") == RECIPE
            and protocols_match(state,manifest_ref) and state.get("code") == code_bindings()
            and state.get("motion_adapter_config") == runtime.motion_adapter.configuration()
            and set(state.get("trainable_state", {})) == set(named), "Checkpoint lineage/config/trainable scope differs")
    with torch.no_grad():
        for name, p in named.items():
            value = state["trainable_state"][name]
            require(value.shape == p.shape and value.dtype == p.dtype and bool(torch.isfinite(value).all()),
                    "Invalid saved tensor: " + name)
            p.copy_(value.to(p.device))
        runtime.motion_adapter.load_state_dict(state["motion_adapter_state"], strict=True)
    require({n: tensor_sha(p) for n, p in named.items()}
            == {n: tensor_sha(p) for n, p in state["trainable_state"].items()}, "Reloaded tensors differ")
    return state


def raw_G0_probe(runtime, cached):
    with runtime.guard.work("raw_original_G0_zero_branch_probe"), runtime.torch.no_grad():
        state, timestep, noise = objective_inputs(runtime, cached, derive("preflight", "objective"), runtime.empty.device)
        prediction = runtime.model.apply_model(state, timestep, condition(cached, state.device)).detach().cpu()
    return dict(state=state.cpu(), timestep=timestep.cpu(), noise=noise.cpu(), prediction=prediction)


def real_preflight(runtime, named, cached, manifest_ref, out, frozen_before, raw_probe,alternate_e63):
    torch = runtime.torch
    from .training_diagnostics import capture_time_embedding,gradient_and_LR_estimates,same_state_swap_E
    with runtime.guard.work("real_Bcanvas_Xprime_gradient_and_reload_preflight"):
        with capture_time_embedding(runtime) as time_embeddings:
            loss, audit, probe = objective(runtime, cached, derive("preflight", "objective"))
        require(torch.equal(probe["state"], raw_probe["state"])
                and torch.equal(probe["reference"], raw_probe["prediction"]), "LoRA/branch off did not restore original G0")
        require(torch.equal(probe["prediction"], raw_probe["prediction"]), "Zero-initialized branches must preserve G0 exactly")
        loss.backward()
        gradient_report = gradients(named); check_frozen(runtime, named)
        require(len(time_embeddings)>=2 and all(row['finite'] for row in time_embeddings),
                'Real reference/student time embedding observations required')
        scale_estimates=gradient_and_LR_estimates(runtime,named,cached['E63'],alternate_e63,
            time_embeddings[-1]['base_time_embed_RMS'],motion_lrs=RECIPE['motion_learning_rate_choices'],
            lora_lr=RECIPE['learning_rate'])
        for p in named.values(): p.grad = None
        checkpoint = save_checkpoint(runtime, named, manifest_ref, out / "zero_update_preflight.pt",
            epoch=0, updates=0, microsteps=0, pending=0, preflight=True)
        before = {name: tensor_sha(p) for name, p in named.items()}
        with torch.no_grad():
            for p in named.values(): p.zero_()
        require(any(tensor_sha(named[name]) != digest for name, digest in before.items()), "Clear fixture did not clear")
        reload_trainables(runtime, named, checkpoint, manifest_ref)
        require({name: tensor_sha(p) for name, p in named.items()} == before, "Save-clear-load trainable state differs")
        with torch.no_grad():
            replay = predict(runtime, cached, probe["state"].to(runtime.empty.device),
                probe["timestep"].to(runtime.empty.device), lora_on=True, motion_on=True).detach().cpu()
        require(torch.equal(replay, probe["prediction"]), "Save-clear-load prediction differs")
        check_frozen(runtime, named)
        after = frozen_fingerprints(runtime, named)
        require(after == frozen_before, "Frozen G0/E/parser bytes changed")
    swap_E=same_state_swap_E(runtime,cached,alternate_e63,
        probe['state'].to(runtime.empty.device),probe['timestep'].to(runtime.empty.device))
    return dict(schema=PREFLIGHT_SCHEMA, status="passed", manifest=manifest_ref, recipe=RECIPE,
        **protocol_metadata(manifest_ref),
        code=code_bindings(), actual_updates=0, optimizer_created=False,optimizer_scope=None,
        actual_Xprime_gradient_checked=True, gradients=gradient_report, objective=audit,
        zero_initialized_branches_equal_original_G0=True, disabled_branches_restore_original_G0=True,
        frozen_G0_E_parser_bytes_exact=True, frozen_fingerprints=after,
        saved_cleared_reloaded_trainable_state_exact=True, saved_cleared_reloaded_prediction_exact=True,
        clear_scope="all LoRA and G-owned motion adapter; same runtime, fresh-process check remains separate",
        E_enters_UNet=True, checkpoint=checkpoint,
        actual_motion_branch_diagnostics=dict(time_embeddings=time_embeddings,same_state_swap_E=swap_E,
            first_step_gradient_scale_estimates=scale_estimates,actual_training_updates=0,
            zero_branch_has_no_forward_motion_effect_yet=True),quality_improvement_claimed=False)


def final_replay(runtime, cached):
    with runtime.guard.work("final_trained_and_disabled_G0_replay_probe"), runtime.torch.no_grad():
        state, timestep, noise = objective_inputs(runtime, cached, derive("final", "replay"), runtime.empty.device)
        prediction = predict(runtime, cached, state, timestep, lora_on=True, motion_on=True)
        reference = predict(runtime, cached, state, timestep, lora_on=False, motion_on=False)
    return dict(sample_id=cached["sample_id"], state=state.cpu(), timestep=timestep.cpu(), noise=noise.cpu(),
        prediction=prediction.cpu(), reference=reference.cpu(), teacher_latent_sha256=tensor_sha(cached["teacher_latent"]),
        E63_sha256=tensor_sha(cached["E63"]), B_concat_sha256=tensor_sha(cached["B_concat"]),
        empty_text_sha256=tensor_sha(cached["empty_text"]))


def verify_fresh_reload(runtime, named, cached, state, checkpoint_ref, terminal, out):
    torch = runtime.torch
    require(state.get("final_checkpoint_eligible") is True and state.get("preflight_only") is False
            and state.get("actual_updates", 0) > 0 and state.get("accumulation_pending_microbatches") == 0
            and type(state.get("producer_pid")) is int and state["producer_pid"] > 0
            and state["producer_pid"] != os.getpid(), "A genuine final checkpoint from a different process is required")
    replay = state["replay_probe"]
    require(replay["sample_id"] == cached["sample_id"]
            and all(replay[key + "_sha256"] == tensor_sha(cached[key])
                    for key in ("teacher_latent", "E63", "B_concat", "empty_text")), "Fresh replay cache provenance differs")
    with runtime.guard.work("fresh_process_actual_Gtheta_prediction_reload"), torch.no_grad():
        device = runtime.empty.device
        reconstructed = runtime.model.q_sample(cached["teacher_latent"].to(device),
            replay["timestep"].to(device), noise=replay["noise"].to(device))
        require(torch.equal(reconstructed.cpu(), replay["state"]), "Fresh replay noisy state differs")
        actual = predict(runtime, cached, reconstructed, replay["timestep"].to(device), lora_on=True, motion_on=True)
        base = predict(runtime, cached, reconstructed, replay["timestep"].to(device), lora_on=False, motion_on=False)
        require(torch.equal(actual.cpu(), replay["prediction"]) and torch.equal(base.cpu(), replay["reference"]),
                "Fresh-process trained/base prediction differs")
    check_frozen(runtime, named)
    save_new(out / "fresh_reload_report.json", dict(schema="bcanvas_motion_fresh_reload_v1", status="passed",
        manifest=state["manifest"], actual_training_updates=state["actual_updates"],
        checkpoint=checkpoint_ref, **protocol_metadata(state['manifest']), recipe=RECIPE, code=code_bindings(),
        optimizer_scope=state['optimizer_scope'],
        checkpoint_producer_pid=state["producer_pid"], fresh_process_pid=os.getpid(),
        all_trainable_weights_exact=True, Gtheta_prediction_exact=True, disabled_G0_prediction_exact=True,
        real_teacher_state_reconstructed_exact=True, evaluation_optimizer_updates=0,
        checkpoint_training_terminal=terminal, quality_improvement_claimed=False))


def run(args, manifest_ref, manifest):
    require(args.execute, "Only an explicit root --execute launch may use GPU")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True",
            "Existing root GPU0/resource/determinism environment required")
    schedule = schedule_for(len(manifest["records"]), manifest["schedule_epochs"])
    chosen_optimizer_scope=None
    if args.mode=='train':chosen_optimizer_scope=make_optimizer_scope(args.motion_learning_rate)
    preflight_terminal_ref = None
    if args.mode == "train":
        require(args.preflight and args.preflight_sha256, "Bind the actual successful real-Xprime GPU preflight")
        scope_path(args.preflight)
        prior = read_bound(dict(path=args.preflight, sha256=args.preflight_sha256))
        require(prior.get("schema") == PREFLIGHT_SCHEMA and prior.get("status") == "passed"
                and prior.get("manifest") == manifest_ref and prior.get("recipe") == RECIPE
                and protocols_match(prior,manifest_ref) and prior.get("code") == code_bindings()
                and all(prior.get(key) is True for key in ("actual_Xprime_gradient_checked",
                    "zero_initialized_branches_equal_original_G0", "disabled_branches_restore_original_G0",
                    "frozen_G0_E_parser_bytes_exact", "saved_cleared_reloaded_trainable_state_exact",
                    "saved_cleared_reloaded_prediction_exact", "E_enters_UNet")), "Actual preflight lineage/scope differs")
        preflight_terminal_ref = binding(Path(args.preflight).parent / "terminal_report.json")
        preflight_terminal = read_bound(preflight_terminal_ref)
        require(preflight_terminal.get("schema") == TERMINAL_SCHEMA and preflight_terminal.get("mode") == "preflight"
                and preflight_terminal.get("completed") is True and preflight_terminal.get("actual_updates") == 0
                and preflight_terminal.get("manifest") == manifest_ref and preflight_terminal.get("code") == code_bindings(),
                "Successful preflight must also have a genuine completed cleanup/terminal")
    training_terminal_ref = training_terminal = checkpoint_ref = None
    if args.mode == "reload-check":
        require(args.checkpoint and args.checkpoint_sha256 and args.training_terminal and args.training_terminal_sha256,
                "Bind genuine completed training terminal and final checkpoint")
        checkpoint_ref = dict(path=args.checkpoint, sha256=args.checkpoint_sha256)
        training_terminal_ref = dict(path=args.training_terminal, sha256=args.training_terminal_sha256)
        scope_path(checkpoint_ref["path"]); scope_path(training_terminal_ref["path"])
        training_terminal = read_bound(training_terminal_ref)
        validate_optimizer_scope(training_terminal.get('optimizer_scope'),formal=True)
        chosen_optimizer_scope=training_terminal['optimizer_scope']
        require(training_terminal.get("schema") == TERMINAL_SCHEMA and training_terminal.get("completed") is True
                and training_terminal.get("mode") == "train" and training_terminal.get("manifest") == manifest_ref
                and training_terminal.get("code") == code_bindings() and training_terminal.get("recipe") == RECIPE
                and protocols_match(training_terminal,manifest_ref)
                and training_terminal.get("final_checkpoint") == checkpoint_ref
                and training_terminal.get("actual_updates") == len(schedule)//RECIPE["effective_batch"]
                and training_terminal.get("microsteps") == len(schedule)
                and training_terminal.get("accumulation_pending_microbatches") == 0
                and training_terminal.get("frozen_G0_E_parser_bytes_exact") is True
                and all(training_terminal.get("changed_tensors", {}).get(k, 0) > 0
                        for k in ("lora", "motion_adapter")), "Incomplete/aborted/unbound training cannot unlock reload")
    out = scope_path(args.out); out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "code_snapshot"; snapshot.mkdir()
    for name, ref in code_bindings().items():
        dest = snapshot / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ref["path"], dest)
    save_new(out / "training_plan.json", dict(manifest=manifest_ref, recipe=RECIPE,
        **protocol_metadata(manifest_ref),
        schedule=schedule, code=code_bindings(), mode=args.mode, root_explicit_execution=True,
        optimizer_scope=chosen_optimizer_scope,
        actual_successful_preflight_terminal=preflight_terminal_ref,
        automatic_followup=False, started_utc=datetime.now(timezone.utc).isoformat()))
    terminal = dict(schema=TERMINAL_SCHEMA, completed=False, mode=args.mode, manifest=manifest_ref,
        actual_updates=0, microsteps=0, optimizer_steps_attempted=0, optimizer_step_in_progress=False,
        actual_update_count_exact=True, accumulation_pending_microbatches=0,
        checkpoints=[], code=code_bindings(), recipe=RECIPE, **protocol_metadata(manifest_ref),
        optimizer_scope=chosen_optimizer_scope,
        producer_pid=os.getpid(), fresh_process_reload_verified=False, validation_completed=False,
        quality_improvement_claimed=False, automatic_followup=False)
    runtime = named = optimizer = None; started = time.monotonic()
    try:
        from .runtime import Runtime
        (out / "runtime").mkdir()
        runtime = Runtime(out / "runtime", Path(args.attributes_python))
        runtime.training_optimizer_scope=chosen_optimizer_scope
        cache = cache_teachers(runtime, manifest["records"], out)
        raw_probe = raw_G0_probe(runtime, cache[0]) if args.mode == "preflight" else None
        named = install_trainables(runtime)
        check_frozen(runtime, named); before = frozen_fingerprints(runtime, named)
        save_new(out / "training_scope.json", dict(trainable_names=list(named), recipe=RECIPE,
            motion_adapter=runtime.motion_adapter.configuration(), frozen_fingerprints=before,
            UNet_checkpointing=runtime.training_checkpointing, clean_G0=True, historical_adapter_loaded=False,
            E_enters_UNet_time_embed=True, A_RGB_context_used=False, B_canvas_only=True,
            noise_schedule_sha256=tensor_sha(runtime.model.alphas_cumprod)))
        if args.mode == "preflight":
            require(len(cache)>1,'A distinct cached E is required for the same-state condition diagnostic')
            save_new(out / "preflight_report.json", real_preflight(runtime, named, cache[0], manifest_ref, out, before, raw_probe,cache[1]['E63']))
            terminal["completed"] = True
            return
        if args.mode == "reload-check":
            state = reload_trainables(runtime, named, checkpoint_ref, manifest_ref)
            require(state["actual_updates"] == training_terminal["actual_updates"]
                    and state["microsteps"] == training_terminal["microsteps"]
                    and state["producer_pid"] == training_terminal["producer_pid"], "Final checkpoint/terminal counts or producer differ")
            verify_fresh_reload(runtime, named, cache[0], state, checkpoint_ref, training_terminal_ref, out)
            require(frozen_fingerprints(runtime, named) == before, "Fresh reload changed frozen bytes")
            terminal.update(completed=True, loaded_checkpoint=checkpoint_ref,
                loaded_training_updates=state["actual_updates"], fresh_process_reload_verified=True,
                fresh_reload_report=binding(out / "fresh_reload_report.json"),
                frozen_G0_E_parser_bytes_exact=True)
            return
        torch = runtime.torch
        optimizer = torch.optim.AdamW([
            dict(params=[p for n,p in named.items() if n.startswith('lora.')],
                 lr=chosen_optimizer_scope['lora_learning_rate'],name='lora'),
            dict(params=[p for n,p in named.items() if n.startswith('motion_adapter.')],
                 lr=chosen_optimizer_scope['motion_learning_rate'],name='motion_adapter')],lr=RECIPE["learning_rate"],
            betas=tuple(RECIPE["betas"]), eps=RECIPE["adam_epsilon"], weight_decay=RECIPE["weight_decay"])
        require({id(p) for group in optimizer.param_groups for p in group["params"]} == {id(p) for p in named.values()},
                "Optimizer escapes the two trainable groups")
        optimizer.zero_grad(set_to_none=True)
        initial = {name: tensor_sha(p) for name, p in named.items()}
        for item in schedule:
            index = item["manifest_index"]
            with runtime.guard.work("Bcanvas_SFT_micro_%06d" % item["microstep"]):
                loss, audit, _ = objective(runtime, cache[index], item["objective_seed"])
                (loss / RECIPE["accumulation_steps"]).backward()
                terminal["microsteps"] += 1
                pending = terminal["microsteps"] % RECIPE["accumulation_steps"]
                terminal["accumulation_pending_microbatches"] = pending
                check_frozen(runtime, named); gradient_report = None
                if pending == 0:
                    gradient_report = gradients(named)
                    norm = torch.nn.utils.clip_grad_norm_(list(named.values()), RECIPE["gradient_clip_norm"], error_if_nonfinite=True)
                    gradient_report["preclip_total_norm"] = float(norm)
                    terminal["optimizer_steps_attempted"] += 1
                    terminal["optimizer_step_in_progress"] = True
                    optimizer.step()
                    terminal["actual_updates"] += 1
                    terminal["optimizer_step_in_progress"] = False
                    require(all(bool(p.isfinite().all()) for p in named.values()), "Optimizer produced nonfinite weights")
                    optimizer.zero_grad(set_to_none=True)
                row = training_record(item, sample_id=manifest["records"][index]["sample_id"],
                    updates=terminal["actual_updates"], pending=pending, gradient_report=gradient_report, audit=audit)
                with (out / "training_log.jsonl").open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            if terminal["microsteps"] % len(cache) == 0:
                terminal["checkpoints"].append(save_checkpoint(runtime, named, manifest_ref,
                    out / ("epoch_%02d.pt" % item["epoch"]), epoch=item["epoch"],
                    updates=terminal["actual_updates"], microsteps=terminal["microsteps"],
                    pending=pending, optimizer=optimizer))
        require(terminal["microsteps"] == len(schedule) and terminal["accumulation_pending_microbatches"] == 0
                and terminal["actual_updates"] == len(schedule)//RECIPE["effective_batch"], "Final actual training counts differ")
        check_frozen(runtime, named)
        require(frozen_fingerprints(runtime, named) == before, "Frozen G0/E/parser bytes changed during SFT")
        changed = {group: sum(tensor_sha(p) != initial[name] for name, p in named.items() if name.startswith(prefix))
                   for group, prefix in (("lora", "lora."), ("motion_adapter", "motion_adapter."))}
        require(all(count > 0 for count in changed.values()), "Both parameter groups must actually change")
        replay = final_replay(runtime, cache[0])
        final = save_checkpoint(runtime, named, manifest_ref, out / "final.pt", epoch=manifest["schedule_epochs"],
            updates=terminal["actual_updates"], microsteps=terminal["microsteps"], pending=0,
            optimizer=optimizer, replay=replay, final=True)
        terminal.update(completed=True, final_checkpoint=final, changed_tensors=changed,
                        frozen_G0_E_parser_bytes_exact=True, deployable_final=False)
    except BaseException as error:
        terminal.update(error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc())
        if terminal["optimizer_step_in_progress"]:
            terminal.update(actual_update_count_exact=False, partial_optimizer_step_possible=True)
        if runtime is not None and named is not None and terminal["microsteps"]:
            try:
                terminal["aborted_state"] = save_checkpoint(runtime, named, manifest_ref, out / "aborted_state.pt",
                    epoch=(terminal["microsteps"]-1)//len(manifest["records"])+1,
                    updates=terminal["actual_updates"], microsteps=terminal["microsteps"],
                    pending=terminal["accumulation_pending_microbatches"], optimizer=optimizer)
            except Exception as save_error:
                terminal["aborted_state_save_error"] = type(save_error).__name__ + ": " + str(save_error)
        raise
    finally:
        cleanup_error = None
        if runtime is not None:
            try:
                if hasattr(runtime, "motion_handle"): runtime.motion_handle.close()
                runtime.close()
            except BaseException as error:
                cleanup_error = error
                terminal.update(completed=False, cleanup_error=type(error).__name__ + ": " + str(error),
                                cleanup_traceback=traceback.format_exc())
        terminal["elapsed_seconds"] = time.monotonic() - started
        save_new(out / "terminal_report.json", terminal)
        if cleanup_error is not None and sys.exc_info()[0] is None:
            raise cleanup_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True); parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--mode", choices=("inspect", "preflight", "train", "reload-check"), default="inspect")
    parser.add_argument("--out"); parser.add_argument("--execute", action="store_true")
    parser.add_argument("--preflight"); parser.add_argument("--preflight-sha256")
    parser.add_argument('--motion-learning-rate',type=float,choices=RECIPE['motion_learning_rate_choices'],
        help='One root-selected finite motion LR after the actual zero-update diagnostic; required for train')
    parser.add_argument("--checkpoint"); parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--training-terminal"); parser.add_argument("--training-terminal-sha256")
    parser.add_argument("--attributes-python", default=str(ROOT / ".envs/attributes/bin/python"))
    args = parser.parse_args()
    if args.mode == "inspect": os.environ["CUDA_VISIBLE_DEVICES"] = ""
    manifest_ref = dict(path=str(Path(args.manifest).absolute()), sha256=args.manifest_sha256)
    manifest, audit = validate_manifest(manifest_ref)
    if args.mode == "inspect":
        print(json.dumps(dict(valid=True, audit=audit, recipe=RECIPE, code=code_bindings(),
            GPU_used=False, models_loaded=False, actual_training_updates=0, training_executed=False), ensure_ascii=False))
        return
    require(args.out, "An exclusive new --out directory is required")
    run(args, manifest_ref, manifest)


if __name__ == "__main__": main()
