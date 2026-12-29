"""Recompute the seven Task 3 tables from the read-only formal ZIP, using CPU only.

Requires Python and NumPy. Rates and Wilson limits are fractions; paired
differences and bootstrap limits are percentage points; all times are seconds.
Correction success = corrected / initially wrong. False Good = wrong / Good.
A rate with no eligible questions is blank in CSV. Wins favor the right system.
"""
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ARCHIVE = WORK.parent / "261101/task3_person1_handoff_2691.zip"
PREFIX = "task3_person1_handoff/"
sys.path.insert(0, str(ARCHIVE / "task3_person1_handoff/code"))
import export_results as original
from compute_metrics import paired_stats

SYSTEMS = original.SYSTEMS


def as_bool(value):
    # Reused from person one's README; bool("False") would give the wrong score.
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"Unexpected Boolean value: {value!r}")


def correction_effect(base, final):
    counts = Counter((base[sid]["correct"], final[sid]["correct"]) for sid in base)
    corrected, damaged = counts[False, True], counts[True, False]
    initially_wrong = counts[False, True] + counts[False, False]
    return {
        "test_samples": len(base),
        "initial_wrong_to_final_correct": corrected,
        "initial_wrong_to_final_wrong": counts[False, False],
        "initial_correct_to_final_correct": counts[True, True],
        "initial_correct_to_final_wrong": damaged,
        "initial_wrong_count": initially_wrong,
        "corrected_count": corrected,
        "damaged_count": damaged,
        "net_improvement": corrected - damaged,
        "correction_success_rate": corrected / initially_wrong if initially_wrong else None,
    }


def stop_behavior(rows):
    counts = Counter(row["stop_reason"] for row in rows)
    false_good = sum(row["stop_reason"] == "good" and not row["correct"] for row in rows)
    known = {"baseline", "good", "repeated_answer", "max_revisions", "invalid_critic_output"}
    return {
        "test_samples": len(rows),
        "good_count": counts["good"],
        "false_good_count": false_good,
        "false_good_rate": false_good / counts["good"] if counts["good"] else None,
        "repeated_answer_count": counts["repeated_answer"],
        "max_revisions_count": counts["max_revisions"],
        "invalid_critic_output_count": counts["invalid_critic_output"],
        "baseline_stop_count": counts["baseline"],
        "other_stop_count": sum(n for reason, n in counts.items() if reason not in known),
    }


def self_check():
    for value, expected in [("True", True), (" false ", False), ("1", True), ("0", False)]:
        assert as_bool(value) is expected
    for value in ("", "unknown", None):
        try:
            as_bool(value)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid Boolean accepted")
    base = {str(i): {"correct": value} for i, value in enumerate([False, False, True, True])}
    final = {str(i): {"correct": value} for i, value in enumerate([True, False, True, False])}
    result = correction_effect(base, final)
    assert all(result[key] == 1 for key in (
        "initial_wrong_to_final_correct", "initial_wrong_to_final_wrong",
        "initial_correct_to_final_correct", "initial_correct_to_final_wrong"))
    assert result["net_improvement"] == 0 and result["correction_success_rate"] == 0.5
    assert correction_effect({"x": {"correct": True}}, {"x": {"correct": True}})["correction_success_rate"] is None
    result = stop_behavior([
        {"stop_reason": "good", "correct": True},
        {"stop_reason": "good", "correct": False},
        {"stop_reason": "repeated_answer", "correct": False}])
    assert result["good_count"] == 2 and result["false_good_count"] == 1
    assert result["false_good_rate"] == 0.5 and result["repeated_answer_count"] == 1
    assert stop_behavior([{"stop_reason": "baseline", "correct": False}])["false_good_rate"] is None


def check_paired_csv(archive, ids, records):
    with io.TextIOWrapper(archive.open(PREFIX + "results/paired_results.csv"),
                          encoding="utf-8-sig", newline="") as handle:
        paired = list(csv.DictReader(handle))
    assert len(paired) == len(ids) == len({row["question_id"] for row in paired})
    assert {row["question_id"] for row in paired} == set(ids)
    for row in paired:
        sid = row["question_id"]
        assert isinstance(sid, str)
        references = json.loads(row["references"])
        assert isinstance(references, list) and all(isinstance(r, str) for r in references)
        assert references == records["baseline"][sid]["references"]
        for system in SYSTEMS:
            for field in ("correct", "exact_match"):
                assert as_bool(row[f"{system}_{field}"]) is records[system][sid][field]
            assert row[f"{system}_status"] == records[system][sid]["status"]


def main():
    self_check()
    with ZipFile(ARCHIVE, "r") as archive, TemporaryDirectory(prefix="task3_person2_") as temporary:
        root = Path(temporary)
        # The original loader needs paths; stage only its inputs in disposable storage.
        members = ["results/selected_ids_2691.json", "data/eval_2691.jsonl", "data/qwen_initial_2691.jsonl"]
        members += [f"results/systems/{system}/results.jsonl" for system in SYSTEMS]
        for member in members:
            target = root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(PREFIX + member))
        metadata = json.loads(archive.read(PREFIX + "metadata/experiment.json"))
        assert metadata["scope"] == "fixed_unified_2691" and metadata["n"] == 2691
        assert metadata["scoring_standard"] == original.ev.SCORING_STANDARD == "relaxed_substring_yesno_v1"
        ids, records = original.load_bundle(root)
        assert all(isinstance(sid, str) for sid in ids)
        assert len(ids) == len(set(ids)) == metadata["n"]
        for system in SYSTEMS:
            for sid in ids:
                row = records[system][sid]
                assert isinstance(row["question_id"], str)
                assert all(type(row[field]) is bool for field in ("correct", "exact_match", "initial_accuracy"))
                assert row["initial_accuracy"] is records["baseline"][sid]["correct"]
                assert row["status"] in {"success", "error"}
                for field in ("revision_count", "critique_count"):
                    assert type(row[field]) is int and row[field] >= 0
                for field in ("postprocess_wall_seconds", "postprocess_processing_seconds"):
                    value = row["timing"][field]
                    assert isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        check_paired_csv(archive, ids, records)
        common = [sid for sid in ids if all(records[system][sid]["status"] == "success" for system in SYSTEMS)]
        assert len(common) == 2689
        for system in SYSTEMS:
            for sid in common:
                for field in ("estimated_combined_seconds", "estimated_combined_wall_seconds"):
                    value = records[system][sid]["timing"][field]
                    assert isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        exported = original.make_tables(ids, records)
        saved_pairs = json.loads(archive.read(PREFIX + "results/paired_statistics.json"))

    tables = {name: [] for name in (
        "overall_metrics", "paired_comparison", "correction_effects", "revision_distribution",
        "stop_reason_analysis", "timing_analysis", "false_good_analysis")}
    summaries = {row["system"]: row for row in exported["summary"]}
    for system in SYSTEMS:
        summary = summaries[system]
        em_low, em_high = original.wilson(summary["n_exact_match"], len(ids))
        tables["overall_metrics"].append({
            "system": system, "test_samples": len(ids),
            "correct_count": summary["n_correct"], "accuracy": summary["accuracy"],
            "accuracy_wilson95_low": summary["accuracy_wilson95_low"],
            "accuracy_wilson95_high": summary["accuracy_wilson95_high"],
            "exact_match_count": summary["n_exact_match"], "exact_match": summary["exact_match"],
            "exact_match_wilson95_low": em_low, "exact_match_wilson95_high": em_high,
            "error_count": summary["n_error"], "average_revisions": summary["mean_revisions"],
            "total_revisions": summary["total_revisions"], "revised_questions": summary["revised_questions"],
            "total_critiques": summary["total_critiques"],
            "average_postprocess_wall_seconds": summary["mean_postprocess_wall_seconds"],
            "average_postprocess_processing_seconds": summary["mean_postprocess_processing_seconds"],
            "scoring_standard": metadata["scoring_standard"],
        })
        rows = [records[system][sid] for sid in ids]
        stops = {"system": system, **stop_behavior(rows)}
        tables["stop_reason_analysis"].append(stops)
        tables["false_good_analysis"].append({key: stops[key] for key in (
            "system", "test_samples", "good_count", "false_good_count", "false_good_rate")})
        p50, p90 = np.quantile([row["timing"]["postprocess_wall_seconds"] for row in rows],
                                [0.5, 0.9], method="linear")
        tables["timing_analysis"].append({
            "system": system, "test_samples": len(ids),
            "average_postprocess_wall_seconds": summary["mean_postprocess_wall_seconds"],
            "average_postprocess_processing_seconds": summary["mean_postprocess_processing_seconds"],
            "p50_postprocess_wall_seconds": float(p50), "p90_postprocess_wall_seconds": float(p90),
            "common_successful_samples": len(common),
            "common_successful_combined_estimate_seconds": statistics.mean(
                records[system][sid]["timing"]["estimated_combined_seconds"] for sid in common),
            "common_successful_combined_wall_estimate_seconds": statistics.mean(
                records[system][sid]["timing"]["estimated_combined_wall_seconds"] for sid in common),
            "timing_standard": metadata["timing_standard"],
            "quantile_method": "linear",
            "combined_time_note": "Historical initial successful request + postprocess; estimate, not contemporaneous end-to-end latency. Baseline reuses cached initial answers.",
        })
        if system != "baseline":
            effect = {"system": system, **correction_effect(records["baseline"], records[system])}
            assert effect["net_improvement"] == summary["n_correct"] - summaries["baseline"]["n_correct"]
            tables["correction_effects"].append(effect)
    tables["revision_distribution"] = exported["revision_distribution"]
    for left, right in (("baseline", "sft"), ("baseline", "ppo275"), ("sft", "ppo275")):
        stat = paired_stats(records[left], records[right], ids, "correct")
        saved = saved_pairs[f"{left}_to_{right}"]["relaxed_accuracy"]
        for key, value in stat.items():
            if isinstance(value, (float, list)):
                assert np.allclose(value, saved[key], rtol=1e-12, atol=1e-12), (left, right, key)
            else:
                assert value == saved[key], (left, right, key)
        low, high = stat["paired_bootstrap_95_percentage_points"]
        tables["paired_comparison"].append({
            "left_system": left, "right_system": right, "test_samples": stat["n"],
            "wins": stat["wins"], "losses": stat["losses"],
            "both_correct": stat["both_correct"], "both_wrong": stat["both_wrong"],
            "net_correct_gain": stat["net_correct_gain"],
            "accuracy_difference_pp": stat["delta_percentage_points"],
            "paired_bootstrap95_low_pp": low, "paired_bootstrap95_high_pp": high,
            "mcnemar_exact_two_sided_p": stat["mcnemar_exact_two_sided_p"],
            "bootstrap_replicates": stat["bootstrap_replicates"], "bootstrap_seed": stat["bootstrap_seed"],
            "wins_definition": "right correct, left wrong",
            "scoring_standard": metadata["scoring_standard"], "statistical_note": stat["note"],
        })

    output = (WORK / "tables").resolve()
    assert output.is_relative_to(WORK)
    output.mkdir(exist_ok=True)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        temporary = path.with_suffix(".csv.tmp")
        original.csv_file(temporary, rows)
        temporary.replace(path)
        print(f"TABLE {path} | rows={len(rows)} | bytes={path.stat().st_size}")
    print(f"\nN={len(ids)}; common successful timing N={len(common)}; scoring={metadata['scoring_standard']}")
    for row in tables["overall_metrics"]:
        print(f"OVERALL {row['system']}: correct={row['correct_count']}/{row['test_samples']}, "
              f"accuracy={row['accuracy']:.6%} [{row['accuracy_wilson95_low']:.6%}, {row['accuracy_wilson95_high']:.6%}], "
              f"EM={row['exact_match_count']} ({row['exact_match']:.6%}) "
              f"[{row['exact_match_wilson95_low']:.6%}, {row['exact_match_wilson95_high']:.6%}], "
              f"errors={row['error_count']}, avg_revisions={row['average_revisions']:.6f}, "
              f"revisions={row['total_revisions']}, revised_questions={row['revised_questions']}, "
              f"critiques={row['total_critiques']}")
    for row in tables["paired_comparison"]:
        print(f"PAIRED {row['left_system']} -> {row['right_system']}: wins={row['wins']}, losses={row['losses']}, "
              f"both_correct={row['both_correct']}, both_wrong={row['both_wrong']}, net={row['net_correct_gain']}, "
              f"delta={row['accuracy_difference_pp']:.6f} pp, "
              f"CI=[{row['paired_bootstrap95_low_pp']:.6f}, {row['paired_bootstrap95_high_pp']:.6f}] pp, "
              f"McNemar p={row['mcnemar_exact_two_sided_p']:.12g}")
    for row in tables["correction_effects"]:
        print("CORRECTION", row)
    for row in tables["stop_reason_analysis"]:
        print("STOP", row)
    for row in tables["timing_analysis"]:
        print(f"TIME {row['system']}: postprocess wall={row['average_postprocess_wall_seconds']:.6f}s, "
              f"processing={row['average_postprocess_processing_seconds']:.6f}s, "
              f"P50={row['p50_postprocess_wall_seconds']:.6f}s, P90={row['p90_postprocess_wall_seconds']:.6f}s, "
              f"common combined={row['common_successful_combined_estimate_seconds']:.6f}s, "
              f"common combined wall={row['common_successful_combined_wall_estimate_seconds']:.6f}s")
    print("Rates are fractions in CSV; differences are percentage points; time unit is seconds.")
    print("Correction success denominator: all initially wrong questions. False Good denominator: Good; blank if zero.")
    print("Baseline zero extra postprocessing is not zero inference time; combined times include historical initial latency.")
    print("Combined times are estimates, not contemporaneous end-to-end measurements. Paired p-values are unadjusted.")


if __name__ == "__main__":
    main()
