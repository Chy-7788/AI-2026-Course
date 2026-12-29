"""Offline Llama reference-guided annotation, followed by reference-free critic SFT.

Only the untrained Llama base sees gold annotations in this construction step.
Qwen initial answers are data. No Qwen reviewer is called.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from criticlab.data import exact_match, joined_examples, read_rows, sha256, write_json
from criticlab.models import LlamaCritic
from criticlab.prompts import annotation_messages, critic_messages


def parse_annotation(text, answer_ok):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    fields = {"rationale_correct", "evidence_consistent", "rationale_comparison", "reference_conflict", "feedback"}
    if set(value) != fields:
        raise ValueError("Annotation fields do not match the schema")
    for name in ("rationale_correct", "evidence_consistent"):
        if type(value[name]) is not bool:
            raise ValueError(f"{name} must be Boolean")
    for name in fields - {"rationale_correct", "evidence_consistent"}:
        if not isinstance(value[name], str):
            raise ValueError(f"{name} must be a string")
    if len(value["rationale_comparison"].split()) < 5:
        raise ValueError("Missing comparison of candidate and standard rationale")
    good = answer_ok and value["rationale_correct"] and value["evidence_consistent"]
    if good and value["feedback"].strip():
        raise ValueError("A Good assessment must have empty feedback; if a premise is wrong, rationale_correct must be false")
    if not good and len(value["feedback"].split()) < 8:
        raise ValueError("Bad annotation lacks specific correction advice")
    if "[Good]" in value["feedback"] or "[Bad]" in value["feedback"]:
        raise ValueError("Feedback must not contain conflicting verdict markers")
    lower = value["feedback"].lower()
    if not answer_ok and any(p in lower for p in ("candidate answer is correct", "candidate's answer is correct", "candidate final answer is correct", "correct final answer should be preserved")):
        raise ValueError("The candidate answer differs from the standard answer; feedback incorrectly calls it correct")
    return value, "Good" if good else "Bad"


def choose(rows, limit, seed):
    if limit and limit < len(rows):
        selected = set(random.Random(seed).sample(range(len(rows)), limit))
        return [row for i, row in enumerate(rows) if i in selected]
    return rows


def read_generated_cache(path):
    """Recover the final interrupted annotation-cache line."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records = {}
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"Corrupt interior annotation line: {path}:{index + 1}")
            path.write_text("".join(lines[:index]), encoding="utf-8")
            break
        if row["id"] in records:
            raise ValueError(f"Duplicate annotation id {row['id']}")
        records[row["id"]] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", type=Path, default=Path("supervision"))
    parser.add_argument("--train-limit", type=int, default=6500)
    parser.add_argument("--val-limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-cache", type=Path, help="Reuse validated annotations of the SAME original examples")
    parser.add_argument("--full-precision", action="store_true", help="Use BF16/FP16 annotation inference on a sufficiently large GPU")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for split, limit in [("train", args.train_limit), ("val", args.val_limit)]:
        data = args.source / f"processed_data/{split}_api.jsonl"
        log = args.source / f"logs/qwen_initial_{split}_{6500 if split == 'train' else 500}.jsonl"
        rows = list(joined_examples(data, log, split))
        inputs[split] = choose(rows, limit, args.seed)
    eval_ids = {str(row["sample_id"]) for row in read_rows(args.source / "processed_data/test_eval_api.jsonl")}
    train_ids = {row["id"] for row in inputs["train"]}
    val_ids = {row["id"] for row in inputs["val"]}
    if train_ids & val_ids or (train_ids | val_ids) & eval_ids:
        raise ValueError("Training/validation/evaluation source IDs overlap")
    identity = {"base_model": args.base_model, "seed": args.seed,
                "ids": {split: [r["id"] for r in rows] for split, rows in inputs.items()},
                "source_hashes": {str(p.relative_to(args.source)): sha256(p) for p in [
                    args.source / "processed_data/train_api.jsonl", args.source / "processed_data/val_api.jsonl",
                    args.source / "processed_data/test_eval_api.jsonl", args.source / "logs/qwen_initial_train_6500.jsonl",
                    args.source / "logs/qwen_initial_val_500.jsonl"]}}
    identity_file = args.output / "identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError("Output directory belongs to different source data or sample selection")
    write_json(identity_file, identity)
    if args.seed_cache:
        cached_identity = json.loads((args.seed_cache / "identity.json").read_text())
        if any(cached_identity[k] != identity[k] for k in ("base_model", "source_hashes")):
            raise ValueError("Seed cache must use the same base and original data/log files")
        for split, rows in inputs.items():
            destination = args.output / f"{split}.jsonl"
            if destination.exists():
                continue
            sources = {r["id"]: r for r in rows}
            with destination.open("w", encoding="utf-8") as handle:
                for cached in read_rows(args.seed_cache / f"{split}.jsonl"):
                    if cached["id"] not in sources:
                        continue
                    row = sources[cached["id"]]
                    if cached["candidate"] != row["candidate"] or cached["ground_truth"] != row["ground_truth"]:
                        raise ValueError("Cached candidate/reference differs from the original real sample")
                    target = cached["messages"][-1]
                    cached["messages"] = critic_messages(row["example"], row["candidate"]) + [target]
                    cached["cache_provenance"] = str(args.seed_cache)
                    handle.write(json.dumps(cached, ensure_ascii=False) + "\n")
    model = LlamaCritic(args.base_model, quantized=not args.full_precision)
    report = {"annotation_model": args.base_model, "annotation_method": "reference_guided_llama_bootstrap",
              "answer_supervision": "normalized exact match to ground_truth.answers",
              "rationale_supervision": "Llama compares candidate rationale and gold_rationale, then verifies retrieved evidence",
              "critic_inputs_contain_ground_truth": False, "qwen_used_as_reviewer": False,
              "seed": args.seed, "train_val_overlap": 0, "test_eval_overlap": 0, "splits": {}}
    for split, rows in inputs.items():
        output = args.output / f"{split}.jsonl"
        completed = read_generated_cache(output)
        rejected_path = args.output / f"{split}.rejected.jsonl"
        rejected = read_generated_cache(rejected_path)
        if not set(completed) <= {r["id"] for r in rows}:
            raise ValueError("Unexpected checkpoint IDs")
        pending = [r for r in rows if r["id"] not in completed and r["id"] not in rejected]
        with output.open("a", encoding="utf-8") as handle:
            for offset in range(0, len(pending), args.batch_size):
                batch = pending[offset:offset + args.batch_size]
                flags = [exact_match(r["candidate"]["answer"], r["ground_truth"]["answers"]) for r in batch]
                prompts = [annotation_messages(r, ok) for r, ok in zip(batch, flags)]
                responses = model.complete_batch(prompts, 320, repetition_penalty=1.08)
                for row, ok, prompt, response in zip(batch, flags, prompts, responses):
                    errors = []
                    annotation = None
                    for attempt in range(3):
                        try:
                            if response["finish_reason"] == "length":
                                raise ValueError("Annotation was truncated")
                            annotation, label = parse_annotation(response["text"], ok)
                            break
                        except (ValueError, json.JSONDecodeError) as error:
                            errors.append(str(error))
                            if attempt == 2:
                                write_json(args.output / "last_failure.json", {"id": row["id"], "response": response,
                                                                            "errors": errors})
                                rejected_row = {"id": row["id"], "split": split, "errors": errors,
                                                "response": response, "reason": "failed_strict_annotation_validation"}
                                with rejected_path.open("a", encoding="utf-8") as rejected_handle:
                                    rejected_handle.write(json.dumps(rejected_row, ensure_ascii=False) + "\n")
                                rejected[row["id"]] = rejected_row
                                break
                            repair = prompt + [{"role": "assistant", "content": response["text"]},
                                {"role": "user", "content": f"Fix the JSON schema or missing content: {error}. Return only the corrected JSON."}]
                            response = model.complete(repair, 384, repetition_penalty=1.08)
                    if annotation is None:
                        continue
                    target = "[Good]" if label == "Good" else "[Bad] " + annotation["feedback"].strip()
                    record = {"id": row["id"], "split": split, "messages": critic_messages(row["example"], row["candidate"])
                              + [{"role": "assistant", "content": target}], "label": label,
                              "candidate": row["candidate"], "ground_truth": row["ground_truth"],
                              "assessment": {"answer_correct": ok, **annotation},
                              "annotation_output": response, "annotation_retries": len(errors)}
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed[row["id"]] = record
                counts = Counter(r["label"] for r in completed.values())
                progress = {"stage": "supervision", "split": split, "done": len(completed),
                            "rejected": len(rejected), "total": len(rows), "counts": dict(counts)}
                write_json(args.output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        report["splits"][split] = {"rows": len(completed), "class_counts": dict(Counter(r["label"] for r in completed.values())),
                                   "sha256": sha256(output),
                                   "selected_rows": len(rows), "rejected_ids": list(rejected),
                                   "reference_conflicts": sum(bool(r["assessment"]["reference_conflict"]) for r in completed.values())}
    report["limitation"] = "Llama-assisted bootstrap labels require human auditing; they are not independent human critic gold labels."
    write_json(args.output / "manifest.json", report)


if __name__ == "__main__":
    main()
