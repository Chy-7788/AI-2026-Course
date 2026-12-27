"""CPU-only provenance contract for new motion-teacher supervision.

This does not bless old candidates, create labels, load networks, or train.
A genuinely executed producer and complete native AI reviews must exist first.
The new fullmask student is intentionally independent of the closed erasure run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
BASE_SHA = "2a208a7ded5d42dcb0c0ec908b23c631002091e06afe7e76d16cd11079f8d4e3"
SPLIT_SHA = "d34ab2a11af15284bb8ad1b712222dd0f22704785e512337be3c9f113c51507d"
MANIFEST_SCHEMA = "motion_teacher_supervised_teachers_v1"
EXECUTION_SCHEMA = "motion_teacher_execution_v1"
RECEIPT_SCHEMA = "motion_teacher_candidate_receipt_v1"
REVIEW_SCHEMA = "motion_teacher_native_AI_review_v1"
RULE_SCHEMA = "motion_teacher_AI_screening_rule_v1"
CHECKPOINT_SCHEMA = "motion_teacher_fullmask_epsilon_SFT_checkpoint_v1"
TEACHER_COMMIT = "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"
TEACHER_WEIGHT_SPECS = (
    ("appearance_feature_extractor.pth", 3387959, "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5"),
    ("motion_extractor.pth", 112545506, "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5"),
    ("spade_generator.pth", 221813590, "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee"),
    ("warping_module.pth", 182180086, "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282"),
    ("stitching_retargeting_module.pth", 2393098, "3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611"),
)

# This is a declared new course protocol, not the old rectangular-erasure one.
STUDENT_PROTOCOL = dict(
    schema="motion_teacher_student_fullmask_v1", resolution=512,
    original_G0="SD2 inpainting", base_checkpoint_sha256=BASE_SHA,
    initial_latent="pure_standard_Gaussian_no_A_VAE",
    mask="all ones; all 512x512 pixels editable",
    masked_image="constant zero in model [-1,1] space, encoded by the frozen G0 VAE",
    masked_image_contains_A_pixels=False, full_A_latent_encoded=False,
    A_RGB_context_used=False, A_identity_embedding_is_G_input=False,
    learned_condition="frozen A E63 -> G-owned residual at original text token76",
    text_condition="caption derived only from A E features",
    E_feature_order=["expression51", "rotation9_row_major", "geometry3"],
    B_required=False, FaRL_used=False, external_E_guidance=False,
    external_identity_guidance=False, source_face_pasted=False,
    source_background_retention_required=False,
    same_protocol_for_G0_and_Gtheta=True,
    zero_adapter_is_pretrained_motion_control=False,
    requested_DDIM_steps=45, actual_DDIM_steps=46, eta=1., CFG=1., precision="FP32",
)

# Small-N mode establishes whether learning is feasible, not generalization.
RECIPE = dict(
    schema="motion_teacher_small_N_learning_feasibility_recipe_v1",
    initialization="clean_original_G0", parent_adapter=None, parent_updates=0,
    method="standard_epsilon_supervised_LoRA_and_E_adapter",
    rank=4, alpha=4., seed=20261029, learning_rate=5e-5,
    effective_batch=4, microbatch=1, accumulation_steps=4, maximum_epochs=4,
    minimum_distinct_sources=4, one_teacher_per_source_and_proxy_group=True,
    epsilon_MSE_weight=1., G0_prediction_MSE_weight=.1,
    E_training=False, base_UNet_training=False, VAE_training=False,
    text_encoder_training=False, teacher_training=False, policy_gradient=False,
    external_identity_gradient=False, decoded_training_loss=False,
    teacher_pixel_preprocessing="RGB square; explicit BICUBIC resize to512 if needed; no enhancement or face paste",
    weight_per_qualified_teacher=1., online_generation=False,
    teacher_is_noisy_supervision=True, small_N_proves_generalization=False,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path):
    path = Path(path).absolute()
    return dict(path=str(path), sha256=sha(path))


def read_bound(reference):
    require(isinstance(reference, dict) and isinstance(reference.get("path"), str)
            and isinstance(reference.get("sha256"), str), "Explicit path/SHA binding required")
    path = Path(reference["path"]).absolute()
    require(path.is_file() and sha(path) == reference["sha256"], "Bound bytes changed: " + str(path))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_file(reference):
    require(isinstance(reference, dict) and isinstance(reference.get("path"), str)
            and isinstance(reference.get("sha256"), str), "Explicit image/artifact binding required")
    require(Path(reference["path"]).is_file() and sha(reference["path"]) == reference["sha256"],
            "Bound image/artifact bytes changed")
    return reference


def same_file_binding(left, right):
    """Compare file identity while retaining producer image metadata verbatim."""
    return (isinstance(left, dict) and isinstance(right, dict)
            and left.get("sha256") == right.get("sha256")
            and isinstance(left.get("path"), str) and isinstance(right.get("path"), str)
            and Path(left["path"]).absolute() == Path(right["path"]).absolute())


def current_run_path(path):
    path = Path(path).absolute()
    require(path.is_relative_to(ROOT / "outputs/course/motion_teacher_v1"),
            "New motion-teacher/student execution namespace required")
    return path


def _not_fixture(value):
    require(value.get("engineering_fixture_only", False) is False,
            "Engineering fixtures can never authorize real training")


def validate_rule(reference):
    rule = read_bound(reference)
    _not_fixture(rule)
    require(rule.get("schema") == RULE_SCHEMA and rule.get("frozen") is True
            and rule.get("reviewer_kind") == "AI" and rule.get("independent_human_ground_truth") is False
            and rule.get("B_required") is False and rule.get("identity_closeness_to_internal_identity_used") is False
            and rule.get("uncertain_is_acceptance") is False
            and rule.get("detection_failure_is_acceptance") is False
            and rule.get("quality_before_ranking") is True,
            "Frozen AI quality/motion/anonymization rubric required; no B-matching objective")
    require(all(isinstance(rule.get(k), str) and rule[k].strip() for k in
                ("quality_rubric", "attribute_rubric", "anonymization_rubric", "ambiguity_policy")),
            "Explicit independent rubrics required")
    return rule


def normalize_candidate_ledger(execution, plan):
    """Structural mapping ONLY; this function cannot authorize training.

    The producer's raw input_plan/pairs/candidates remain the evidence.  A new
    source_motion_image key is added only to returned copies for manifest code.
    No execution or per-failure receipt is fabricated or written to disk.
    """
    require(plan.get("schema") == "motion_teacher_pilot_inputs_v1"
            and plan.get("task_definition", {}).get("B_required") is False
            and plan.get("task_definition", {}).get("closeness_to_internal_identity_required") is False,
            "Actual A/internal-synthetic-identity input plan required")
    planned = plan["pairs"]
    planned_by_id = {r["candidate_id"]: r for r in planned}
    ledger = execution["candidates"]
    require(len(planned) == 8 and len(planned_by_id) == len(planned)
            and len(ledger) == len(planned),
            "Complete original candidate denominator must remain visible")
    rows = {}
    for row in ledger:
        cid = row["candidate_id"]
        require(cid in planned_by_id and cid not in rows, "Missing/unplanned/duplicated candidate")
        expected = planned_by_id[cid]
        require(all(row.get(k) == expected.get(k) for k in
                    ("candidate_id", "sample_id", "source_image", "internal_identity"))
                and expected.get("split") == "train",
                "Actual candidate input pair differs from frozen plan")
        require(row.get("status") in ("generated", "failed"), "Retain failed candidates; no replacement")
        if row["status"] == "generated":
            require(isinstance(row.get("output"), dict) and isinstance(row.get("receipt"), dict),
                    "Generated candidate must retain actual output and receipt bindings")
        else:
            require("output" not in row and "receipt" not in row
                    and isinstance(row.get("error"), str) and bool(row["error"].strip()),
                    "Actual failed row must retain its error, with no fabricated output or receipt")
        rows[cid] = dict(row, source_motion_image=row["source_image"])
    require(set(rows) == set(planned_by_id), "Full execution ledger does not close the plan")
    counts = {status: sum(r["status"] == status for r in ledger) for status in ("generated", "failed")}
    require(all(execution.get(k) == v for k, v in counts.items())
            and execution.get("unattempted") == 0 and sum(counts.values()) == len(planned),
            "Actual terminal counts must close every planned candidate")
    return rows


def validate_execution(reference):
    terminal_path = current_run_path(reference["path"])
    execution = read_bound(reference)
    _not_fixture(execution)
    from .generate_pilot import PROTOCOL as actual_teacher_protocol
    require(execution.get("schema") == EXECUTION_SCHEMA and execution.get("completed") is True
            and execution.get("code_commit") == TEACHER_COMMIT
            and execution.get("protocol") == actual_teacher_protocol
            and execution.get("actual_training_updates") == 0
            and execution.get("optimizer_created") is False,
            "A genuinely completed, frozen new motion-teacher execution is required")
    before = execution.get("frozen_state_before")
    require(isinstance(before, str) and len(before) == 64
            and all(c in "0123456789abcdef" for c in before)
            and execution.get("frozen_state_after") == before
            and execution.get("frozen_weights_unchanged") is True,
            "Actual before/after frozen-teacher state hashes must agree")
    check_file(execution["producer_code"])
    require(Path(execution["producer_code"]["path"]).absolute()
            == (ROOT / "course/motion_teacher_v1/generate_pilot.py").absolute(),
            "Actual reviewed new teacher producer required")
    plan = read_bound(execution["input_plan"])
    _not_fixture(plan)
    require(plan.get("split", {}).get("sha256") == SPLIT_SHA,
            "Actual input plan must retain the original immutable split")
    split = read_bound(plan["split"])
    train = {r["sample_id"]: r for r in split["records"] if r["split"] == "train"}
    rows = normalize_candidate_ledger(execution, plan)
    producer_plan_ref = binding(terminal_path.parent / "execution_plan.json")
    producer_plan = read_bound(producer_plan_ref)
    require(producer_plan == dict(input_plan=execution["input_plan"],
                                 producer_code=execution["producer_code"], protocol=execution["protocol"]),
            "Actual producer execution plan must bind the terminal input/code/protocol")
    weights = execution["teacher_weights"]
    require(isinstance(weights, list) and len(weights) == len(TEACHER_WEIGHT_SPECS),
            "All five pinned actual teacher weights required")
    by_name = {Path(w["path"]).name: w for w in weights}
    require(len(by_name) == len(weights), "Teacher weights must be unique")
    for name, size, expected_sha in TEACHER_WEIGHT_SPECS:
        weight = by_name[name]
        require(weight["sha256"] == expected_sha and Path(weight["path"]).stat().st_size == size,
                "Teacher weight differs from pinned official bytes")
        check_file(weight)
    planned_by_id = {p["candidate_id"]: p for p in plan["pairs"]}
    for cid, row in rows.items():
        expected = planned_by_id[cid]
        require(row["sample_id"] in train, "Teacher motion input must belong to immutable train split")
        preparation = read_bound(expected["existing_prepared"])
        require(preparation.get("source_sha256") == train[row["sample_id"]]["source_sha256"]
                and preparation.get("source_512_sha256") == expected["source_image"]["sha256"]
                and Path(preparation["source_512_path"]).absolute()
                    == Path(expected["source_image"]["path"]).absolute(),
                "Actual source preparation must bind the original train A and exact RGB512 motion input")
        check_file(row["source_motion_image"])
        check_file(row["internal_identity"])
        if row["status"] == "failed":
            continue
        receipt = read_bound(row["receipt"])
        _not_fixture(receipt)
        require(receipt.get("schema") == RECEIPT_SCHEMA
                and receipt.get("teacher_kind") == "frozen_motion_transfer"
                and receipt.get("teacher_engine") == "LivePortrait"
                and receipt.get("actual_training_updates") == 0 and receipt.get("optimizer_created") is False
                and receipt.get("producer_plan") == producer_plan_ref
                and receipt.get("protocol") == execution["protocol"]
                and receipt.get("teacher_weights") == weights
                and all(receipt.get(k) == expected.get(k) for k in
                        ("candidate_id", "sample_id", "internal_identity"))
                and receipt.get("source_motion_image") == expected["source_image"],
                "Actual frozen-teacher receipt/input binding differs")
        check_file(row["output"])
        require(receipt.get("output") == row["output"] and receipt.get("raw_output") == row["output"]
                and receipt.get("resolution") == [512, 512]
                and row["output"]["sha256"] not in
                    (row["source_motion_image"]["sha256"], row["internal_identity"]["sha256"]),
                "Teacher must be the actual native generated output, never either input copied")
    return execution, rows


def validate_reviews(references, execution_reference, rows, rule_reference):
    require(isinstance(references, list) and len(references) == 2,
            "Actual root and independent full-pilot native AI reviews required")
    reviews, by_ids = [], []
    for reference in references:
        review = read_bound(reference)
        _not_fixture(review)
        require(review.get("schema") == REVIEW_SCHEMA and review.get("frozen") is True
                and review.get("reviewer_kind") == "AI"
                and review.get("independent_human_ground_truth") is False
                and review.get("actual_native_image_review") is True
                and review.get("execution") == execution_reference
                and review.get("screening_rule") == rule_reference,
                "Native full-pilot AI review must bind the exact execution and rubric")
        indexed = {r["candidate_id"]: r for r in review["candidates"]}
        require(len(indexed) == len(review["candidates"]) and set(indexed) == set(rows),
                "Every generated/failed candidate needs an image-bound review; no cherry-picked subset")
        for cid, candidate in rows.items():
            decision = indexed[cid]
            require(decision.get("candidate_receipt") == candidate.get("receipt")
                    and decision.get("output") == candidate.get("output")
                    and decision.get("verdict") in ("accept", "reject", "uncertain")
                    and all(decision.get(k) in ("pass", "fail", "uncertain")
                            for k in ("quality", "attributes", "anonymization"))
                    and isinstance(decision.get("rationale"), str) and bool(decision["rationale"].strip()),
                    "Each actual AI verdict needs all three dimensions and its rationale")
            require(decision["verdict"] != "accept" or
                    (candidate["status"] == "generated" and all(decision[k] == "pass"
                     for k in ("quality", "attributes", "anonymization"))),
                    "Failure/uncertainty cannot be accepted")
        reviews.append(review)
        by_ids.append(indexed)
    require({r.get("role") for r in reviews} == {"root", "independent"}
            and len({r.get("reviewer_id") for r in reviews}) == 2
            and all(isinstance(r.get("reviewer_id"), str) and r["reviewer_id"].strip() for r in reviews),
            "Two distinct actual AI reviewers, including independent review, are required")
    return {cid for cid in rows if all(indexed[cid]["verdict"] == "accept" for indexed in by_ids)}


def validate_manifest(reference):
    manifest = read_bound(reference)
    _not_fixture(manifest)
    require(manifest.get("schema") == MANIFEST_SCHEMA and manifest.get("frozen") is True
            and manifest.get("formal_training_manifest") is True and manifest.get("B_required") is False
            and manifest.get("base_checkpoint_sha256") == BASE_SHA
            and manifest.get("student_protocol") == STUDENT_PROTOCOL
            and manifest.get("recipe") == RECIPE,
            "New fullmask clean-G0 student manifest/protocol/recipe required")
    split = read_bound(manifest["split"])
    require(manifest["split"]["sha256"] == SPLIT_SHA, "Existing train/val/test split must remain unchanged")
    train = {r["sample_id"]: r for r in split["records"] if r["split"] == "train"}
    validate_rule(manifest["screening_rule"])
    executions = {}
    for item in manifest["executions"]:
        reference = item["execution"]
        require(reference["sha256"] not in executions, "Duplicate execution reference")
        execution, rows = validate_execution(reference)
        accepted = validate_reviews(item["native_AI_reviews"], reference, rows, manifest["screening_rule"])
        executions[reference["sha256"]] = (reference, rows, accepted)
    records = manifest["records"]
    require(len(records) >= RECIPE["minimum_distinct_sources"],
            "Small-N feasibility requires at least four genuine distinct train A, never duplicated")
    ids, groups, source_shas, teacher_shas = set(), set(), set(), set()
    for record in records:
        sid = record["sample_id"]
        require(sid in train and sid not in ids and record.get("split") == "train",
                "At most one teacher per original training source; validation/test forbidden")
        fixed = train[sid]
        group = fixed["group_id"]
        require(group not in groups and fixed["source_sha256"] not in source_shas,
                "At most one teacher per train proxy group/original image")
        require(record.get("group_id") == group and record.get("weight") == 1.,
                "Teacher group and initial unit weight must match")
        eref, rows, accepted = executions[record["execution"]["sha256"]]
        cid = record["candidate_id"]
        require(record["execution"] == eref and cid in accepted and rows[cid]["sample_id"] == sid
                and record["teacher"] == rows[cid]["output"],
                "Formal teacher needs two actual native accepts of its exact produced bytes")
        check_file(record["source_original_image"])
        require(record["source_original_image"]["sha256"] == fixed["source_sha256"],
                "Source image must bind the original immutable training split")
        if record["source_original_image"] != rows[cid]["source_motion_image"]:
            source_preparation = read_bound(record["source_motion_preparation"])
            require(source_preparation.get("source_sha256") == fixed["source_sha256"]
                    and source_preparation.get("source_512_path") == rows[cid]["source_motion_image"]["path"]
                    and source_preparation.get("source_512_sha256") == rows[cid]["source_motion_image"]["sha256"],
                    "Actual motion input must be the bound preparation of this original train A")
        require(record["teacher"]["sha256"] not in teacher_shas, "Duplicate teacher image")
        row = record["row"]
        source = row["source"]
        source_plan = read_bound(record["A_input_plan"])
        _not_fixture(source_plan)
        source_rows = [r for r in source_plan["sources"] if r["sample_id"] == sid]
        require(source_plan.get("frozen") is True and len(source_rows) == 1
                and row["source"] == source_rows[0]["source"]
                and row["caption"] == source_rows[0]["caption"],
                "A source metadata and deterministic caption must come verbatim from the bound source-only plan")
        require(row.get("sample_id") == sid and row.get("split") == "train"
                and source.get("sample_id") == sid and source.get("split") == "train"
                and source.get("group_id") == group
                and same_file_binding(dict(path=source["image_path"], sha256=source["image_sha256"]),
                                      rows[cid]["source_motion_image"])
                and Path(source["original_path"]).absolute() == Path(record["source_original_image"]["path"]).absolute()
                and "reference" not in row,
                "A-only runtime row must bind the actual original train motion input")
        prompt = row["caption"]["prompt"]
        require(isinstance(prompt, str) and hashlib.sha256(prompt.encode()).hexdigest() == row["caption"]["prompt_sha256"]
                and row["caption"].get("source_features") == source["features"],
                "Text condition must be the frozen caption derived from A features")
        require(record.get("A_condition_preparation") == "runtime_fullmask_only",
                "Rebuild fullmask A-only E conditions in the runtime; never reuse old rectangle tensors")
        ids.add(sid); groups.add(group); source_shas.add(fixed["source_sha256"])
        teacher_shas.add(record["teacher"]["sha256"])
    return manifest, dict(sources=len(ids), jointly_accepted_teachers=len(records),
                         engineering_fixture=False, GPU_used=False, models_loaded=False,
                         actual_training_updates=0, small_N_proves_generalization=False)


def schedule_for(count, epochs=4):
    require(type(count) is int and count >= RECIPE["minimum_distinct_sources"],
            "At least four distinct accepted A required")
    require(type(epochs) is int and 1 <= epochs <= RECIPE["maximum_epochs"], "One to four epochs required")
    require(count * epochs % RECIPE["effective_batch"] == 0,
            "Complete effective batches required; no padding or duplicated teachers")
    rng, schedule = random.Random(RECIPE["seed"]), []
    for epoch in range(1, epochs + 1):
        order = list(range(count)); rng.shuffle(order)
        for index in order:
            raw = f"motion_teacher_student|{RECIPE['seed']}|{index}|{epoch}"
            seed = int.from_bytes(hashlib.sha256(raw.encode()).digest()[:4], "big") & 0x7fffffff
            schedule.append(dict(epoch=epoch, manifest_index=index, microstep=len(schedule), objective_seed=seed))
    return schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    manifest, audit = validate_manifest(dict(path=str(Path(args.manifest).absolute()), sha256=args.manifest_sha256))
    schedule = schedule_for(len(manifest["records"]), args.epochs)
    print(json.dumps(dict(valid=True, audit=audit, microsteps=len(schedule),
                          optimizer_updates_planned=len(schedule)//RECIPE["effective_batch"],
                          training_executed=False, quality_improvement_claimed=False)))


if __name__ == "__main__":
    main()
