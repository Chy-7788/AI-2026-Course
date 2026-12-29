"""Measure held-out answer exact match and record evidence verdicts separately."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from criticlab.data import read_rows, sha256, write_json
from criticlab.models import LlamaCritic, QwenAPI
from run_demo import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("source"))
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, default=Path("adapter"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    args = parser.parse_args()
    rows = list(read_rows(args.source / "processed_data/test_eval_api.jsonl"))
    if args.limit > 0:
        indices = random.Random(args.seed).sample(range(len(rows)), min(args.limit, len(rows)))
        rows = [rows[i] for i in indices]
    logs = {str(r["id"]): r for r in read_rows(args.source / "logs/qwen_initial_test_eval_3000.jsonl")}
    training = json.loads((args.adapter / "training_complete.json").read_text())
    excluded = set(training["source_ids"]["train"]) | set(training["source_ids"]["val"])
    if {str(r["sample_id"]) for r in rows} & excluded:
        raise ValueError("Evaluation IDs leaked into supervised data")
    critic = LlamaCritic(args.base_model, args.adapter, require_trained=True)
    answerer = QwenAPI()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".jsonl")
    completed = {r["id"]: r for r in read_rows(checkpoint)} if checkpoint.exists() else {}
    if not set(completed) <= {str(r["sample_id"]) for r in rows}:
        raise ValueError("Evaluation checkpoint belongs to a different sample selection")
    with checkpoint.open("a", encoding="utf-8") as handle:
        for row in rows:
            sid = str(row["sample_id"])
            if sid not in completed:
                result = execute(row, critic, answerer, initial_record=logs[sid])
                completed[sid] = result
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"evaluated {len(completed)}/{len(rows)}", flush=True)
    results = list(completed.values())
    count = len(results)
    report = {"n": count, "seed": args.seed, "initial_exact_match": sum(r["evaluation"]["initial_exact_match"] for r in results) / count,
              "final_exact_match": sum(r["evaluation"]["final_exact_match"] for r in results) / count,
              "mean_revisions": sum(r["revision_count"] for r in results) / count,
              "mean_seconds": sum(r["seconds"] for r in results) / count,
              "critic_acceptance_rate": sum(r["accepted"] for r in results) / count,
              "training_manifest_sha256": sha256(args.adapter / "training_complete.json"),
              "ids": [r["id"] for r in results],
              "note": "Answer EM is measured against held-out references after inference. Critic acceptance is a separate metric."}
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
