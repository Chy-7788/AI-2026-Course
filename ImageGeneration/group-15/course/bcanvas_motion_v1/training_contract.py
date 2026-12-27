"""CPU-only provenance contract for real reviewed B-canvas Xprime supervision.

This module neither assembles teachers nor assigns image labels. A manifest
must bind the actual new-scope producer, terminal, C and two frozen AI reviews.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import random

from .common import (BASE_SHA, NAMESPACE, PROTOCOL, ROOT, binding,
                     code_bindings as sampler_code_bindings, image_check,
                     read_bound, require, sha, validate_plan)
from .generate_lp_official import KIND as LP_KIND, TEACHER_PROTOCOL as LP_TEACHER_PROTOCOL

NATIVE_KIND='SD2_G0_Bcanvas_E_guidance_v1'
NATIVE_TEACHER_PROTOCOL=dict(schema='bcanvas_native_teacher_generation_v1',teacher_kind=NATIVE_KIND,
    sampling_protocol=PROTOCOL,course_E_used_by_teacher=True)

MANIFEST_SCHEMA = "bcanvas_motion_supervised_teachers_v1"
REVIEW_SCHEMA = "bcanvas_native_AI_review_v1"
CHECKPOINT_SCHEMA = "bcanvas_motion_epsilon_SFT_checkpoint_v1"
PREFLIGHT_SCHEMA = "bcanvas_motion_real_Xprime_preflight_v1"
TERMINAL_SCHEMA = "bcanvas_motion_SFT_terminal_v1"
SPLIT_SHA = "d34ab2a11af15284bb8ad1b712222dd0f22704785e512337be3c9f113c51507d"
STUDENT_PROTOCOL = dict(schema="bcanvas_motion_student_condition_v1",
    base_checkpoint_sha256=BASE_SHA, initialization="clean_original_G0",
    base_sampling_template_semantics='student_base_sampling_protocol is the unchanged G0 sampling template; its false learned-branch flags do not describe trained Gtheta. This student protocol and the actual paired evaluation protocol describe the learned branch.',
    A_input="detached frozen E63 only", A_RGB_context_used=False,
    B_context="B-only local semantic mask and masked-B latent with empty text",
    E_route="G-owned zero-start MotionTimeAdapter hook on UNet time_embed output",
    motion_adapter_hidden_dim=128, motion_adapter_output_dim=1280,
    trained_groups=["original_attention_LoRA_rank4_alpha4", "motion_time_adapter"],
    G0_reference="LoRA disabled and motion adapter disabled", external_guidance_in_training=False,
    target="accepted actual final C latent; never A or B reconstruction target",
    base_E_VAE_text_parser_frozen=True, no_identity_matching_loss=True)
RECIPE = dict(method="standard_epsilon_MSE_LoRA_and_motion_time_adapter",
    initialization="same_clean_original_SD2_G0", parent_checkpoint=None, parent_updates=0,
    rank=4, alpha=4., seed=20261029, resolution=512, precision="FP32",
    learning_rate=5e-5, learning_rate_role='fixed LoRA learning rate',
    motion_learning_rate_choices=[1e-4,5e-4,1e-3],motion_learning_rate_selection='one explicit root choice after real zero-update diagnostics',
    effective_batch=4, microbatch=1, accumulation_steps=4,
    default_epochs=4, maximum_epochs=16, maximum_updates=100,
    minimum_distinct_A=16, maximum_distinct_A=32,
    epsilon_MSE_weight=1., G0_prediction_MSE_weight=.1,
    timestep_min=0, timestep_max_inclusive=999, gradient_clip_norm=1.,
    optimizer="AdamW", betas=[.9, .999], adam_epsilon=1e-8, weight_decay=0.,
    E_condition="detached frozen A expression51/rotation9/geometry3 -> G-owned time_embed residual",
    UNet_context="B-only semantic mask and masked-B latent, original empty text",
    target="one seeded frozen-VAE encode of the actual accepted final Xprime C",
    reference="identical noisy state, timestep, B concat and empty text; LoRA off and motion adapter off",
    E_training=False, parser_training=False, base_UNet_training=False,
    VAE_training=False, text_encoder_training=False, external_guidance_in_loss=False,
    decoded_attribute_or_identity_loss=False, B_identity_matching_loss=False,
    policy_gradient=False, online_generation=False, automatic_extension=False)


def make_optimizer_scope(motion_learning_rate):
    require(type(motion_learning_rate) in (float,int)
        and motion_learning_rate in RECIPE['motion_learning_rate_choices'],
        'Root must explicitly choose one finite motion learning rate after diagnostics')
    return dict(schema='bcanvas_root_finite_optimizer_scope_v1',
        lora_learning_rate=RECIPE['learning_rate'],motion_learning_rate=float(motion_learning_rate),
        selected_by_root=True,automatic_learning_rate_search=False)


def validate_optimizer_scope(scope,formal=False):
    if scope is None:
        require(not formal,'Actual finite training needs its explicit optimizer group scope')
        return
    require(isinstance(scope,dict) and scope==make_optimizer_scope(scope.get('motion_learning_rate')),
            'Actual selected group learning rates or root finite scope differ')


def scope_path(path):
    value = Path(path).resolve()
    require(value.is_relative_to(NAMESPACE.resolve()), "Only the new B-canvas namespace is allowed")
    require(value != NAMESPACE.resolve(), "An exclusive child run path is required")
    return value


def scope_reference(reference):
    scope_path(reference["path"])
    return read_bound(reference)


def code_bindings():
    paths = [Path(__file__), Path(__file__).with_name("train.py"),
        Path(__file__).with_name("conditioning.py"), Path(__file__).with_name("runtime.py"),
        Path(__file__).with_name("common.py"), Path(__file__).with_name("training_diagnostics.py"),
        Path(__file__).with_name("generate_lp_official.py"), ROOT / "course/diffusion_sft_v1/lora.py",
        ROOT / "course/diffusion_sft_v1/resource.py",
        ROOT / "course/ab_condition_v1/train_preflight.py",
        ROOT / "course/official_ab_audit_v1/memory.py"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): binding(path) for path in paths}


def derive(sample_id, role, index=0):
    value = f"bcanvas_SFT|{RECIPE['seed']}|{sample_id}|{role}|{index}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big") & 0x7fffffff


def schedule_for(count, epochs=4):
    require(type(count) is int and RECIPE["minimum_distinct_A"] <= count <= RECIPE["maximum_distinct_A"],
            "Freeze 16-32 distinct qualified train A; never pad teachers")
    require(type(epochs) is int and 1 <= epochs <= RECIPE["maximum_epochs"], "Invalid finite epoch scope")
    require(count * epochs % RECIPE["effective_batch"] == 0,
            "Final effective batch must be complete; no silent truncation or repetition")
    require(count * epochs // RECIPE["effective_batch"] <= RECIPE["maximum_updates"],
            "Frozen trial exceeds 100 optimizer updates")
    rng, schedule = random.Random(RECIPE["seed"]), []
    for epoch in range(1, epochs + 1):
        order = list(range(count)); rng.shuffle(order)
        for index in order:
            schedule.append(dict(epoch=epoch, manifest_index=index, microstep=len(schedule) + 1,
                                 objective_seed=derive(str(index), "objective", epoch)))
    return schedule


def maximum_finite_epochs(count):
    require(type(count) is int and RECIPE['minimum_distinct_A']<=count<=RECIPE['maximum_distinct_A'],
            'Freeze only actual distinct qualified A; do not pad the teacher list')
    allowed=[epoch for epoch in range(1,RECIPE['maximum_epochs']+1)
        if count*epoch%RECIPE['effective_batch']==0
        and count*epoch//RECIPE['effective_batch']<=RECIPE['maximum_updates']]
    require(allowed,'No complete finite batch schedule exists for the real teacher count')
    return max(allowed)


def _validate_LP_execution(execution_ref,terminal_ref):
    from .generate_lp_official import validate as validate_LP_plan,COMMIT
    execution,terminal=scope_reference(execution_ref),scope_reference(terminal_ref)
    require(Path(execution_ref['path']).parent==Path(terminal_ref['path']).parent,
            'LP execution and terminal must be same actual run')
    for report in (execution,terminal):
        require(report.get('schema')=='bcanvas_LP_official_actual_execution_v1'
            and report.get('teacher_kind')==LP_KIND and report.get('teacher_generation_protocol')==LP_TEACHER_PROTOCOL
            and report.get('producer_code')==binding(Path(__file__).with_name('generate_lp_official.py'))
            and report.get('LP_commit')==COMMIT and report.get('actual_training_updates')==0
            and report.get('optimizer_created') is False and report.get('automatic_training') is False,
            'Actual frozen LP source/weights/method provenance required, never SD2-labelled LP')
    require(type(terminal.get('completed')) is bool and terminal.get('schedule_closed') is True
        and terminal.get('unattempted')==0 and terminal.get('frozen_weights_unchanged') is True
        and terminal.get('frozen_before')==terminal.get('frozen_after')
        and execution['plan']==terminal['plan'] and 'error' not in terminal,
        'Actual LP finite closure/freeze/plan differs; an aborted producer cannot qualify')
    plan=validate_LP_plan(execution['plan'])
    As={c['sample_id']:c['Arow'] for c in plan['cases']};Bs={c['b_id']:c['Brow'] for c in plan['cases']}
    expected=[{k:c[k] for k in ('candidate_id','sample_id','b_id','seed')} for c in plan['cases']]
    require(execution['candidates']==[{**p,'status':'unattempted'} for p in expected],
        'LP execution changed its frozen finite schedule')
    ledger={c['candidate_id']:c for c in terminal['candidates']}
    require(len(ledger)==len(terminal['candidates'])==len(expected)
        and set(ledger)=={p['candidate_id'] for p in expected}
        and terminal.get('generated')==sum(c['status']=='generated' for c in ledger.values())
        and terminal.get('failed')==sum(c['status']=='failed' for c in ledger.values())
        and terminal['generated']+terminal['failed']==len(expected),'LP denominator/failures changed')
    for p in expected:
        require(all(ledger[p['candidate_id']].get(k)==v for k,v in p.items()),'LP source/B/seed changed')
    return execution,terminal,plan,As,Bs,ledger


def _validate_execution(execution_ref, terminal_ref,teacher_kind=NATIVE_KIND):
    if teacher_kind==LP_KIND:return _validate_LP_execution(execution_ref,terminal_ref)
    require(teacher_kind==NATIVE_KIND,'Unknown explicit teacher kind')
    execution, terminal = scope_reference(execution_ref), scope_reference(terminal_ref)
    require(Path(execution_ref["path"]).parent == Path(terminal_ref["path"]).parent,
            "Execution and terminal must be from the same actual run")
    require(execution.get("schema") == terminal.get("schema") == "bcanvas_motion_actual_pilot_execution_v1"
            and terminal.get("completed") is True and terminal.get("unattempted") == 0,
            "An actual closed new-scope producer terminal is required")
    current_code = sampler_code_bindings()
    for report in (execution, terminal):
        require(report.get("protocol") == PROTOCOL and report.get("code") == current_code
                and report.get("actual_training_updates") == 0 and report.get("optimizer_created") is False
                and report.get("automatic_training") is False and report.get("guidance") == "motion",
                "Teacher must be current frozen G0 B-canvas motion generation, not an old/control student")
    require(execution["plan"] == terminal["plan"], "Producer plan binding differs")
    plan, As, Bs = validate_plan(execution["plan"])
    start, count = execution["selected_start"], execution["selected_count"]
    require(type(start) is int and type(count) is int and 0 <= start < len(plan["pairs"])
            and 0 < count <= len(plan["pairs"]) - start, "Invalid frozen producer slice")
    expected = plan["pairs"][start:start + count]
    require(execution["candidates"] == [{**pair, "status": "unattempted"} for pair in expected],
            "Actual producer slice differs from its pre-generation plan")
    ledger = {row["candidate_id"]: row for row in terminal["candidates"]}
    require(len(ledger) == len(terminal["candidates"]) == count
            and set(ledger) == {row["candidate_id"] for row in expected}, "Terminal denominator differs")
    require(terminal.get("generated") == sum(row["status"] == "generated" for row in ledger.values())
            and terminal.get("failed") == sum(row["status"] == "failed" for row in ledger.values())
            and terminal["generated"] + terminal["failed"] == count, "Terminal silently dropped failed cases")
    for pair in expected:
        actual = ledger[pair["candidate_id"]]
        require(all(actual.get(key) == pair[key] for key in ("candidate_id", "sample_id", "b_id", "seed")),
                "Terminal source/B/seed changed")
    return execution, terminal, plan, As, Bs, ledger


def _validate_review(reference, role, execution_ref, terminal_ref, ledger, As, Bs):
    review = scope_reference(reference)
    require(review.get("schema") == REVIEW_SCHEMA and review.get("frozen") is True
            and review.get("reviewer_kind") == "AI" and review.get("role") == role
            and review.get("actual_native_image_review") is True
            and review.get("engineering_fixture_only") is False
            and review.get("execution_plan") == execution_ref
            and review.get("execution_terminal") == terminal_ref
            and isinstance(review.get("reviewer_id"), str) and review["reviewer_id"].strip(),
            "Bind a real frozen current-run native AI review, never fixtures or human labels")
    rows = {row["candidate_id"]: row for row in review["candidates"]}
    generated = {cid for cid, row in ledger.items() if row["status"] == "generated"}
    require(len(rows) == len(review["candidates"]) and set(rows) == generated,
            "Review must preserve every generated C in this terminal, including rejects and uncertainties")
    for cid, row in rows.items():
        actual = ledger[cid]
        require(all(row.get(key) == actual[key] for key in ("sample_id", "b_id", "seed", "output")),
                "Native review refers to a different real image")
        require(row.get("decision") in ("accept", "reject", "uncertain")
                and all(row.get(key) in ("pass", "fail", "uncertain")
                        for key in ("quality", "motion", "appearance_change"))
                and isinstance(row.get("rationale"), str) and row["rationale"].strip(),
                "Explicit native three-way decisions and rationale are required")
        require(row["decision"] != "accept" or all(row[key] == "pass"
                for key in ("quality", "motion", "appearance_change")), "An uncertain/failing dimension cannot accept")
    return review, rows


def validate_manifest(reference):
    manifest = scope_reference(reference)
    require(manifest.get("schema") == MANIFEST_SCHEMA and manifest.get("frozen") is True
            and manifest.get("formal_training_manifest") is True
            and manifest.get("base_checkpoint_sha256") == BASE_SHA
            and manifest.get("student_base_sampling_protocol") == PROTOCOL
            and manifest.get("teacher_generation_protocol") in (LP_TEACHER_PROTOCOL,NATIVE_TEACHER_PROTOCOL)
            and manifest.get("recipe") == RECIPE
            and manifest.get("B_identity_similarity_is_acceptance_requirement") is False
            and manifest.get("AI_review_is_human_ground_truth") is False,
            "Only a frozen actual new-scope teacher manifest may unlock SFT")
    split = read_bound(manifest["split"])
    require(manifest["split"]["sha256"] == SPLIT_SHA, "Keep the existing dataset split bytes")
    split_by_id = {row["sample_id"]: row for row in split["records"]}
    records = manifest.get("records", [])
    schedule = schedule_for(len(records), manifest.get("schedule_epochs"))
    seen_ids, seen_groups, seen_sources, seen_targets = set(), set(), set(), set()
    executions, reviews = {}, {}
    generation_protocol=manifest['teacher_generation_protocol'];teacher_kind=generation_protocol['teacher_kind']
    for record in records:
        sid, group = record["sample_id"], record["group_id"]
        require(record.get("split") == "train" and sid in split_by_id
                and split_by_id[sid]["split"] == "train" and split_by_id[sid]["group_id"] == group,
                "Only existing train A may supply supervision")
        require(sid not in seen_ids and group not in seen_groups, "One Xprime per distinct train A/proxy group")
        execution_ref, terminal_ref = record["execution_plan"], record["execution_terminal"]
        key = (execution_ref["sha256"], terminal_ref["sha256"])
        if key not in executions:
            executions[key] = _validate_execution(execution_ref, terminal_ref,teacher_kind)
        execution, terminal, plan, As, Bs, ledger = executions[key]
        cid = record["candidate_id"]
        require(cid in ledger and ledger[cid]["status"] == "generated", "Actual finite teacher C is missing")
        actual = ledger[cid]
        require(sid == actual["sample_id"] and record["Arow"] == As[sid]
                and record["Brow"] == Bs[actual["b_id"]], "A/B bindings differ from actual producer inputs")
        source = record["Arow"]["source"]
        require(source["original_sha256"] == split_by_id[sid]["source_sha256"]
                and sha(source["original_path"]) == source["original_sha256"], "A original/split bytes differ")
        image_check(dict(path=source["image_path"], sha256=source["image_sha256"]))
        require(source["image_sha256"] not in seen_sources, "Duplicate A pixels")
        receipt_ref = record["candidate_receipt"]
        require(Path(receipt_ref["path"]).absolute()
                == (Path(execution_ref["path"]).parent / cid / "receipt.json").absolute(),
                "Bind the actual producer candidate receipt")
        receipt = scope_reference(receipt_ref)
        actual_receipt={k:v for k,v in actual.items() if k!='candidate_receipt'}
        require(receipt == actual_receipt and actual.get('candidate_receipt',receipt_ref)==receipt_ref
                and receipt.get("actual_training_updates") == 0 and receipt.get("optimizer_created") is False,
                "Teacher receipt differs from completed real frozen generation")
        if teacher_kind==NATIVE_KIND:
            require(receipt.get('protocol')==PROTOCOL and receipt.get('actual_steps')==PROTOCOL['actual_DDIM_steps']
                and receipt.get('A_features_only') is True and receipt.get('B_canvas_only') is True,
                'Native diffusion teacher protocol differs')
        else:
            case=next(c for c in plan['cases'] if c['candidate_id']==cid)
            require(receipt.get('teacher_kind')==LP_KIND and receipt.get('teacher_generation_protocol')==LP_TEACHER_PROTOCOL
                and receipt.get('final_stage')=='full_official_pasteback' and receipt.get('hard_B_mask_projection') is False
                and receipt.get('actual_B_crop_mapping')==case['B_crop']['mapping']
                and receipt.get('B_M_c2o')==case['B_crop']['M_c2o']
                and receipt.get('LP_weights')==plan['LP_weights']
                and receipt['output']['sha256']==receipt['official_pasteback']['sha256']
                and receipt.get('no_A_pixel_paste') is True,'Actual official LP final/crop/weights provenance differs')
            require(sha(receipt['official_pasteback']['path'])==receipt['output']['sha256'],
                    'Final LP target must be byte-identical official pasteback; no hidden repair')
        require(record["teacher"] == receipt["output"], "Xprime must be the unmodified accepted final C")
        scope_path(record["teacher"]["path"]); image_check(record["teacher"])
        require(record["teacher"]["sha256"] not in (source["image_sha256"], record["Brow"]["image"]["sha256"])
                and record["teacher"]["sha256"] not in seen_targets, "Copy/duplicate teacher forbidden")
        prepared = scope_reference(receipt["prepared"])
        Ameta, Bmeta = scope_reference(prepared["A_features"]), scope_reference(prepared["B_canvas"])
        require(prepared.get("A_RGB_in_prepared") is False
                and Ameta.get("A_input") == dict(path=source["image_path"], sha256=source["image_sha256"])
                and Ameta.get("A_VAE_encode_count") == 0 and Ameta.get("A_RGB_to_G") is False
                and Bmeta.get("B_input") == record["Brow"]["image"]
                and Bmeta.get("A_crop_or_alignment_reused_for_B") is False
                and all(Bmeta.get(k) == "B only" for k in ("mask_source", "context_source", "initial_latent_source")),
                "A must remain motion-only and all canvas geometry/context/init must come from B")
        for ref in (Ameta["motion_only"], Bmeta["condition"], Bmeta["mask"],
                    Bmeta["B_own_detection"]["fullframe"], Bmeta["B_own_detection"]["crop"]):
            scope_path(ref["path"])
            require(sha(ref["path"]) == ref["sha256"], "Actual prepared tensor/mask/own-B detection changed")
        reviewer_ids = []
        for role in ("root", "independent"):
            review_ref = record[role + "_review"]
            rkey = (review_ref["sha256"], role, *key)
            if rkey not in reviews:
                reviews[rkey] = _validate_review(review_ref, role, execution_ref, terminal_ref, ledger, As, Bs)
            review, reviewed = reviews[rkey]
            require(reviewed[cid]["decision"] == "accept", "Both new native AI reviews must accept this C")
            reviewer_ids.append(review["reviewer_id"])
        require(reviewer_ids[0] != reviewer_ids[1]
                and record["root_review"]["sha256"] != record["independent_review"]["sha256"],
                "Independent reviews require distinct reviewers and artifacts")
        seen_ids.add(sid); seen_groups.add(group); seen_sources.add(source["image_sha256"])
        seen_targets.add(record["teacher"]["sha256"])
    return manifest, dict(qualified_distinct_A=len(records), closed_execution_count=len(executions),
        actual_native_AI_review_artifacts=len(reviews), schedule_epochs=manifest["schedule_epochs"],
        planned_microsteps=len(schedule), planned_optimizer_updates=len(schedule)//RECIPE["effective_batch"],
        source_and_teacher_hashes_verified=True, new_scope_dual_AI_accept_required=True,
        AI_is_human_ground_truth=False, GPU_used=False, models_loaded=False,
        actual_training_updates=0,teacher_kind=teacher_kind,teacher_generation_protocol=generation_protocol,
        student_base_sampling_protocol=PROTOCOL,quality_improvement_claimed=False)
