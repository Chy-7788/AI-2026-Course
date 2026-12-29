"""Load and export the unified 2691-question results using Python's standard library."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import statistics

import evaluate as ev

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("baseline", "sft", "ppo275")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_file(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_bundle(root=ROOT, check_inputs=True):
    root = Path(root)
    ids = read(root / "results/selected_ids_2691.json")
    if len(ids) != len(set(ids)) or len(ids) != 2691:
        raise ValueError("Expected exactly 2691 unique selected IDs")
    all_rows = {}
    for system in SYSTEMS:
        history = list(ev.read_jsonl(root / "results/systems" / system / "results.jsonl"))
        rows = {r["question_id"]: r for r in history}
        if len(history) != len(rows) or set(rows) != set(ids):
            raise ValueError(f"Missing or duplicate result IDs: {system}")
        for row in rows.values():
            if row["scoring_standard"] != ev.SCORING_STANDARD or row["timing"]["timing_standard"] != ev.TIMING_STANDARD:
                raise ValueError("Mixed scoring/timing standards")
            if not row["timing"]["qwen_breakdown_complete"] or not row["timing"]["timing_accounting_consistent"]:
                raise ValueError("Incomplete timing breakdown")
            _, answer, _ = ev.parse_answer(row["final_response"])
            score = ev.score(answer, row["references"])
            if answer != row["final_answer"] or row["correct"] != (row["status"] == "success" and score["relaxed_accuracy"]):
                raise ValueError("Final answer/main score mismatch")
            if row["exact_match"] != (row["status"] == "success" and score["exact_match"]):
                raise ValueError("EM score mismatch")
        all_rows[system] = rows
    for sid in ids:
        base = all_rows["baseline"][sid]
        for rows in all_rows.values():
            if any(rows[sid][key] != base[key] for key in ("question", "references", "initial_response", "initial_answer")):
                raise ValueError("Question, reference or cached initial response differs")
    if check_inputs:
        data, logs = ev.load_inputs(root / "data/eval_2691.jsonl", root / "data/qwen_initial_2691.jsonl")
        if set(data) != set(ids):
            raise ValueError("Input IDs differ from selected/results IDs")
        for sid in ids:
            base = all_rows["baseline"][sid]
            if (data[sid]["question"] != base["question"] or data[sid]["answers"] != base["references"]
                    or logs[sid]["initial_response"]["raw_output"].strip() != base["initial_response"]):
                raise ValueError("Packaged input/cache does not reproduce result identity")
    return ids, all_rows


def wilson(correct, total):
    z = 1.959963984540054
    p = correct / total
    d = 1 + z*z/total
    middle = (p + z*z/(2*total)) / d
    half = z * (p*(1-p)/total + z*z/(4*total*total))**0.5 / d
    return middle-half, middle+half


def make_tables(ids, all_rows):
    common = [sid for sid in ids if all(rows[sid]["status"] == "success" for rows in all_rows.values())]
    summaries, detailed, paired, stops, revisions = [], {}, [], [], []
    for system in SYSTEMS:
        rows = all_rows[system]
        values = [rows[sid] for sid in ids]
        aggregate = ev.summarize(rows, ids, "offline_unified_2691")
        detailed[system] = aggregate
        low, high = wilson(aggregate["n_correct"], len(ids))
        summaries.append({"system": system, "n": len(ids), "n_correct": aggregate["n_correct"],
            "accuracy": aggregate["accuracy"], "accuracy_wilson95_low": low, "accuracy_wilson95_high": high,
            "n_exact_match": aggregate["n_exact_match"], "exact_match": aggregate["exact_match"],
            "n_error": aggregate["n_error"], "mean_revisions": aggregate["mean_revisions"],
            "total_revisions": sum(r["revision_count"] for r in values),
            "revised_questions": sum(r["revision_count"] > 0 for r in values),
            "total_critiques": sum(r["critique_count"] for r in values),
            "qwen_http_attempts": aggregate["qwen_http_attempt_count"], "qwen_retries": aggregate["qwen_retry_count"],
            "mean_initial_historical_api_seconds": aggregate["mean_cached_initial_api_seconds"],
            "mean_postprocess_processing_seconds": aggregate["mean_postprocess_processing_seconds"],
            "mean_postprocess_wall_seconds": aggregate["mean_postprocess_wall_seconds"],
            "mean_trace_io_seconds": aggregate["mean_trace_io_seconds"],
            "full_selection_primary_combined_estimate_seconds": aggregate["mean_estimated_combined_seconds"],
            "mean_combined_wall_estimate_seconds_all_attempted": aggregate["mean_estimated_combined_wall_seconds"],
            "common_successful_timing_n": len(common),
            "common_successful_combined_estimate_seconds": statistics.mean(rows[sid]["timing"]["estimated_combined_seconds"] for sid in common),
            "common_successful_combined_wall_estimate_seconds": statistics.mean(rows[sid]["timing"]["estimated_combined_wall_seconds"] for sid in common),
            "scoring_standard": ev.SCORING_STANDARD, "timing_standard": ev.TIMING_STANDARD})
        for reason in sorted({r["stop_reason"] for r in values}):
            group = [r for r in values if r["stop_reason"] == reason]
            stops.append({"system": system, "stop_reason": reason, "n": len(group), "fraction": len(group)/len(ids),
                "initial_correct": sum(r["initial_accuracy"] for r in group), "final_correct": sum(r["correct"] for r in group)})
        revisions.extend({"system": system, "revisions": count, "n": n, "fraction": n/len(ids)}
            for count, n in sorted(Counter(r["revision_count"] for r in values).items()))
    for sid in ids:
        base = all_rows["baseline"][sid]
        row = {"question_id": sid, "question": base["question"],
            "references": json.dumps(base["references"], ensure_ascii=False), "initial_answer": base["initial_answer"]}
        for system in SYSTEMS:
            result = all_rows[system][sid]
            row.update({f"{system}_{field}": result[field] for field in ("final_answer", "correct", "exact_match", "status",
                "revision_count", "critique_count", "stop_reason", "trace_file", "config_id")})
            row.update({f"{system}_{field}": result["timing"][field] for field in ("postprocess_wall_seconds",
                "postprocess_processing_seconds", "critic_call_seconds", "qwen_call_seconds", "qwen_http_attempt_count",
                "estimated_combined_seconds", "estimated_combined_wall_seconds")})
        row["ppo_minus_sft_correct"] = int(all_rows["ppo275"][sid]["correct"]) - int(all_rows["sft"][sid]["correct"])
        paired.append(row)
    return {"summary": summaries, "paired_results": paired, "stop_reason_breakdown": stops,
            "revision_distribution": revisions, "system_summaries": detailed}


def export_tables(output, tables):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "paired_results", "stop_reason_breakdown", "revision_distribution"):
        csv_file(output / f"{name}.csv", tables[name])
    ev.write_json(output / "summary.json", {"n": 2691, "systems": tables["summary"]})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/exported")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Use a new output directory; packaged formal results are read-only")
    ids, rows = load_bundle()
    export_tables(args.output, make_tables(ids, rows))
    print(f"Exported {len(ids)} aligned questions: {args.output}")
