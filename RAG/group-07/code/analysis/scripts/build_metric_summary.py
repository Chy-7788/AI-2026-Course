"""Build the four supplemental metric summaries from saved CSVs and formal records.

Generate the metric summaries from recorded experiment outputs and the frozen EM bootstrap interval.
"""
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import platform
import statistics
from zipfile import ZipFile

import numpy as np

from analyze_results import ARCHIVE, WORK, SYSTEMS, as_bool, correction_effect, original, paired_stats, stop_behavior
from build_handoff import table

PREFIX = "task3_person1_handoff/"
LABELS = {"baseline": "Ordinary RAG", "sft": "SFT Critic", "ppo275": "PPO Critic"}
PAIRS = (("baseline", "sft"), ("baseline", "ppo275"), ("sft", "ppo275"))
ALPHA = 0.05
INPUTS = ("overall_metrics", "paired_comparison", "correction_effects", "revision_distribution",
          "stop_reason_analysis", "timing_analysis", "false_good_analysis")
FIELDS = ("section", "system", "left_system", "right_system", "metric", "value", "unit", "population_n",
          "numerator", "denominator", "denominator_definition", "ci95_low", "ci95_high", "ci_method",
          "statistical_method", "bootstrap_replicates", "bootstrap_seed", "numpy_version", "interpretation",
          "status", "source", "notes")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def jsonl(archive, member, key):
    with archive.open(PREFIX + member) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    assert all(isinstance(row[key], str) for row in rows)
    mapped = {row[key]: row for row in rows}
    assert len(mapped) == len(rows)
    return mapped


def same(actual, expected):
    if expected is None:
        assert actual == ""
    elif isinstance(expected, (float, int)):
        assert math.isclose(float(actual), expected, rel_tol=1e-11, abs_tol=1e-12), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def load_metrics():
    data = {name: read_csv(WORK / "tables" / f"{name}.csv") for name in INPUTS}
    data["case_comparison"] = read_csv(WORK / "cases/case_comparison.csv")
    with ZipFile(ARCHIVE, "r") as archive:
        meta = json.loads(archive.read(PREFIX + "metadata/experiment.json"))
        source_numpy = json.loads(archive.read(PREFIX + "metadata/verification_report.json"))["analysis_numpy_version"]
        formal_pairs = json.loads(archive.read(PREFIX + "results/paired_statistics.json"))
        ids = json.loads(archive.read(PREFIX + "results/selected_ids_2691.json"))
        assert all(isinstance(sid, str) for sid in ids) and len(ids) == len(set(ids)) == meta["n"] == 2691
        records = {s: jsonl(archive, f"results/systems/{s}/results.jsonl", "question_id") for s in SYSTEMS}
        examples = jsonl(archive, "data/eval_2691.jsonl", "sample_id")
        cache = jsonl(archive, "data/qwen_initial_2691.jsonl", "id")
        assert set(examples) == set(cache) == set(ids)
        assert meta["scoring_standard"] == "relaxed_substring_yesno_v1"
        assert meta["timing_standard"] == "cached_stages_trace_io_excluded_v2"
        assert meta["models"]["ppo275"]["training_complete"] is False
        for system in SYSTEMS:
            assert set(records[system]) == set(ids)
            for sid, row in records[system].items():
                assert examples[sid]["split"] == "test_eval" and row["references"] == examples[sid]["answers"]
                assert row["initial_response"] == records["baseline"][sid]["initial_response"] == cache[sid]["initial_response"]["raw_output"].strip()
                assert row["scoring_standard"] == meta["scoring_standard"]
                assert row["timing"]["timing_standard"] == meta["timing_standard"]
                assert row["timing"]["combined_is_contemporaneous_measurement"] is False
                assert type(row["correct"]) is bool and type(row["exact_match"]) is bool
                assert row["initial_accuracy"] == records["baseline"][sid]["correct"]
                _, answer, _ = original.ev.parse_answer(row["final_response"])
                score = original.ev.score(answer, row["references"])
                assert answer == row["final_answer"]
                assert row["correct"] == (row["status"] == "success" and score["relaxed_accuracy"])
                assert row["exact_match"] == (row["status"] == "success" and score["exact_match"])
            seen = set()
            with archive.open(PREFIX + f"traces/{system}.jsonl") as handle:
                for line in handle:
                    trajectory = json.loads(line)
                    sid, events = trajectory["question_id"], trajectory["events"]
                    assert isinstance(sid, str) and sid in records[system] and sid not in seen
                    seen.add(sid)
                    result = records[system][sid]
                    assert all(event["question_id"] == sid for event in events)
                    assert events[0]["text"] == result["initial_response"]
                    critiques = [e for e in events if e["stage"] == "critique"]
                    revisions = [e for e in events if e["stage"] == "revision"]
                    assert len(critiques) == result["critique_count"] and len(revisions) == result["revision_count"]
                    assert len(critiques) <= meta["settings"]["max_critiques"] and len(revisions) <= meta["settings"]["max_revisions"]
                    for event in critiques:
                        assert original.ev.parse_verdict(event["response"]["text"], event["response"].get("finish_reason", "stop"))[0] == event["verdict"]
                    current = revisions[-1]["response"]["text"].strip() if revisions else result["initial_response"]
                    assert current == result["final_response"]
                    reason = result["stop_reason"]
                    if reason == "good":
                        assert critiques[-1]["verdict"] == "Good"
                    elif reason == "max_revisions":
                        assert len(revisions) == 3 and len(critiques) == 4 and critiques[-1]["verdict"] == "Bad"
                    elif reason == "repeated_answer":
                        previous = [result["initial_response"]] + [e["response"]["text"].strip() for e in revisions[:-1]]
                        assert current in previous
                    elif reason == "invalid_critic_output":
                        assert critiques[-1]["verdict"] == "Invalid" and result["status"] == "error"
                    else:
                        assert system == "baseline" and reason == "baseline"
            assert seen == set(ids)
    common = [sid for sid in ids if all(records[s][sid]["status"] == "success" for s in SYSTEMS)]
    assert len(common) == 2689
    summaries = {row["system"]: row for row in original.make_tables(ids, records)["summary"]}
    maps = {name: {row["system"]: row for row in data[name]} for name in
            ("overall_metrics", "correction_effects", "stop_reason_analysis", "timing_analysis", "false_good_analysis")}
    for name, mapped in maps.items():
        assert len(mapped) == len(data[name])
        assert set(mapped) == (set(SYSTEMS) - {"baseline"} if name == "correction_effects" else set(SYSTEMS))
    assert len(data["paired_comparison"]) == len(PAIRS)
    assert {(r["left_system"], r["right_system"]) for r in data["paired_comparison"]} == set(PAIRS)
    assert len({(r["system"], r["revisions"]) for r in data["revision_distribution"]}) == len(data["revision_distribution"])
    assert len(data["case_comparison"]) == len({r["question_id"] for r in data["case_comparison"]}) == 5
    mapping = {"test_samples": "n", "correct_count": "n_correct", "accuracy": "accuracy",
               "accuracy_wilson95_low": "accuracy_wilson95_low", "accuracy_wilson95_high": "accuracy_wilson95_high",
               "exact_match_count": "n_exact_match", "exact_match": "exact_match", "error_count": "n_error",
               "average_revisions": "mean_revisions", "total_revisions": "total_revisions", "revised_questions": "revised_questions",
               "total_critiques": "total_critiques", "average_postprocess_wall_seconds": "mean_postprocess_wall_seconds",
               "average_postprocess_processing_seconds": "mean_postprocess_processing_seconds", "scoring_standard": "scoring_standard"}
    for system in SYSTEMS:
        for column, source in mapping.items():
            same(maps["overall_metrics"][system][column], summaries[system][source])
        for suffix, value in zip(("low", "high"), original.wilson(summaries[system]["n_exact_match"], len(ids))):
            same(maps["overall_metrics"][system]["exact_match_wilson95_" + suffix], value)
        stops = stop_behavior(list(records[system].values()))
        for name in ("stop_reason_analysis", "false_good_analysis"):
            for field in maps[name][system]:
                same(maps[name][system][field], system if field == "system" else stops[field])
        wall = [records[system][sid]["timing"]["postprocess_wall_seconds"] for sid in ids]
        timing = maps["timing_analysis"][system]
        for column, expected in {
            "test_samples": len(ids), "common_successful_samples": len(common),
            "average_postprocess_wall_seconds": statistics.mean(wall),
            "average_postprocess_processing_seconds": statistics.mean(records[system][sid]["timing"]["postprocess_processing_seconds"] for sid in ids),
            "p50_postprocess_wall_seconds": float(np.quantile(wall, 0.5, method="linear")),
            "p90_postprocess_wall_seconds": float(np.quantile(wall, 0.9, method="linear")),
            "common_successful_combined_wall_estimate_seconds": statistics.mean(records[system][sid]["timing"]["estimated_combined_wall_seconds"] for sid in common),
            "common_successful_combined_estimate_seconds": statistics.mean(records[system][sid]["timing"]["estimated_combined_seconds"] for sid in common),
            "quantile_method": "linear", "timing_standard": meta["timing_standard"],
        }.items():
            same(timing[column], expected)
        if system != "baseline":
            for column, value in correction_effect(records["baseline"], records[system]).items():
                same(maps["correction_effects"][system][column], value)
        distribution = {int(row["revisions"]): row for row in data["revision_distribution"] if row["system"] == system}
        counts = Counter(row["revision_count"] for row in records[system].values())
        assert sum(counts.values()) == len(ids) and set(counts).issubset(range(4))
        for revision in range(4):
            assert int(distribution.get(revision, {}).get("n", 0)) == counts[revision]
            same(distribution.get(revision, {}).get("fraction", 0), counts[revision] / len(ids))
    for row in data["paired_comparison"]:
        left, right = row["left_system"], row["right_system"]
        computed = paired_stats(records[left], records[right], ids, "correct")
        official = formal_pairs[f"{left}_to_{right}"]["relaxed_accuracy"]
        for field in ("n", "wins", "losses", "both_correct", "both_wrong", "net_correct_gain", "delta_percentage_points",
                      "paired_bootstrap_95_percentage_points", "mcnemar_exact_two_sided_p"):
            np.testing.assert_allclose(computed[field], official[field], rtol=1e-12, atol=1e-12)
        for column, field in {"test_samples": "n", "wins": "wins", "losses": "losses", "both_correct": "both_correct",
                              "both_wrong": "both_wrong", "net_correct_gain": "net_correct_gain", "accuracy_difference_pp": "delta_percentage_points",
                              "mcnemar_exact_two_sided_p": "mcnemar_exact_two_sided_p", "bootstrap_replicates": "bootstrap_replicates", "bootstrap_seed": "bootstrap_seed"}.items():
            same(row[column], computed[field])
        for column, value in zip(("paired_bootstrap95_low_pp", "paired_bootstrap95_high_pp"), computed["paired_bootstrap_95_percentage_points"]):
            same(row[column], value)
    for row in data["case_comparison"]:
        sid = row["question_id"]
        assert isinstance(sid, str) and sid in records["baseline"]
        assert json.loads(row["references"]) == examples[sid]["answers"]
        assert row["question"] == examples[sid]["question"]
        assert json.loads(row["document_id_map"]) == [{"document": d["rank"], "doc_id": d["doc_id"], "title": d["title"]} for d in examples[sid]["ctxs"]]
        for system in SYSTEMS:
            assert as_bool(row[system + "_accuracy"]) == records[system][sid]["correct"]
            assert as_bool(row[system + "_em"]) == records[system][sid]["exact_match"]
            for field in ("revision_count", "critique_count", "stop_reason", "final_answer"):
                same(row[system + "_" + field], records[system][sid][field])
    official_em = formal_pairs["sft_to_ppo275"]["exact_match"]
    local_em = paired_stats(records["sft"], records["ppo275"], ids, "exact_match")
    for field in ("n", "wins", "losses", "both_correct", "both_wrong", "net_correct_gain", "delta_percentage_points", "mcnemar_exact_two_sided_p"):
        np.testing.assert_allclose(official_em[field], local_em[field], rtol=1e-12, atol=1e-12)
    return data, maps, meta, source_numpy, official_em, local_em


def build_master(data, maps, meta, source_numpy, official_em, local_em):
    rows, n = [], meta["n"]
    def add(section, metric, value, source, **fields):
        row = dict.fromkeys(FIELDS, "")
        row.update(section=section, metric=metric, value="" if value is None else value, source=source,
                   population_n=n, status="not_applicable" if value is None else "observed")
        assert set(fields).issubset(FIELDS)
        row.update(fields)
        rows.append(row)
    count_units = {"test_samples": "questions", "correct_count": "questions", "exact_match_count": "questions", "error_count": "questions",
                   "total_revisions": "revisions", "revised_questions": "questions", "total_critiques": "critiques"}
    for system in SYSTEMS:
        row = maps["overall_metrics"][system]
        for metric, unit in count_units.items():
            add("A_overall", metric, int(row[metric]), "tables/overall_metrics.csv", system=system, unit=unit, statistical_method="count")
        add("A_overall", "incorrect_answer_count", n - int(row["correct_count"]), "tables/overall_metrics.csv", system=system,
            unit="questions", statistical_method="n - correct_count", notes="Includes all officially incorrect answers; distinct from Error Count (process exceptions).")
        for metric, numerator in (("accuracy", "correct_count"), ("exact_match", "exact_match_count")):
            add("A_overall", metric, 100 * float(row[metric]), "tables/overall_metrics.csv", system=system, unit="%",
                numerator=int(row[numerator]), denominator=n, denominator_definition="All unique question_id; errors retained",
                ci95_low=100 * float(row[metric + "_wilson95_low"]), ci95_high=100 * float(row[metric + "_wilson95_high"]),
                ci_method="two-sided Wilson 95%", statistical_method="relaxed_substring_yesno_v1" if metric == "accuracy" else "normalized_exact_match_v1")
        for metric, unit in (("average_revisions", "revisions/question"), ("average_postprocess_wall_seconds", "s/question"),
                             ("average_postprocess_processing_seconds", "s/question")):
            add("A_overall", metric, float(row[metric]), "tables/overall_metrics.csv", system=system, unit=unit,
                denominator=n, denominator_definition="All unique question_id; errors retained", statistical_method="arithmetic mean")
    for row in data["paired_comparison"]:
        pair = {"left_system": row["left_system"], "right_system": row["right_system"]}
        for field in ("wins", "losses", "both_correct", "both_wrong", "net_correct_gain"):
            add("B_paired_accuracy", field, int(row[field]), "tables/paired_comparison.csv", **pair, unit="questions", statistical_method="paired counts",
                notes="Wins: right correct/left wrong; losses: left correct/right wrong. No independent-sample assumption.")
        decision = "显著提高（双侧 0.05 阈值，未校正 p）" if float(row["mcnemar_exact_two_sided_p"]) < ALPHA else "数值改善，统计不显著"
        add("B_paired_accuracy", "accuracy_difference_pp", float(row["accuracy_difference_pp"]), "tables/paired_comparison.csv", **pair,
            unit="pp", denominator=n, denominator_definition="The same question_id paired between systems",
            ci95_low=float(row["paired_bootstrap95_low_pp"]), ci95_high=float(row["paired_bootstrap95_high_pp"]),
            ci_method="paired percentile Bootstrap 95%", statistical_method="multinomial counts of paired +1/-1/0 differences",
            bootstrap_replicates=int(row["bootstrap_replicates"]), bootstrap_seed=int(row["bootstrap_seed"]), numpy_version=np.__version__,
            interpretation=decision, notes=f"Right minus left; matches official interval (source NumPy {source_numpy}).")
        add("B_paired_accuracy", "mcnemar_exact_two_sided_p", float(row["mcnemar_exact_two_sided_p"]), "tables/paired_comparison.csv", **pair,
            unit="p-value", statistical_method="exact two-sided McNemar; unadjusted", interpretation=decision)
    for row in data["correction_effects"]:
        for field in ("initial_wrong_to_final_correct", "initial_wrong_to_final_wrong", "initial_correct_to_final_correct", "initial_correct_to_final_wrong",
                      "corrected_count", "damaged_count", "net_improvement"):
            add("C_correction", field, int(row[field]), "tables/correction_effects.csv", system=row["system"], unit="questions",
                statistical_method="paired transitions relative to baseline_correct")
        add("C_correction", "correction_success_rate", 100 * float(row["correction_success_rate"]), "tables/correction_effects.csv", system=row["system"],
            unit="%", numerator=int(row["corrected_count"]), denominator=int(row["initial_wrong_count"]),
            denominator_definition="All initially wrong questions by baseline_correct; not revised-only", statistical_method="proportion")
    for system in SYSTEMS:
        bins = {int(row["revisions"]): row for row in data["revision_distribution"] if row["system"] == system}
        for revision in range(4):
            count = int(bins.get(revision, {}).get("n", 0))
            add("D_revisions", f"revision_{revision}_count", count, "tables/revision_distribution.csv", system=system, unit="questions", statistical_method="count",
                notes="Unobserved revision buckets are explicitly zero.")
            add("D_revisions", f"revision_{revision}_share", 100 * count / n, "tables/revision_distribution.csv", system=system,
                unit="%", numerator=count, denominator=n, denominator_definition="All unique question_id", statistical_method="proportion")
        row = maps["stop_reason_analysis"][system]
        for field in ("good_count", "false_good_count", "repeated_answer_count", "max_revisions_count", "invalid_critic_output_count", "baseline_stop_count"):
            count = int(row[field])
            add("D_stopping", field, count, "tables/stop_reason_analysis.csv", system=system, unit="questions", statistical_method="count",
                notes="RAG has no Critic; zero Critic counts do not establish Critic performance." if system == "baseline" else "Good is a stopping judgement, not correctness.")
            if field != "false_good_count":
                add("D_stopping", field.removesuffix("_count") + "_share", 100 * count / n, "tables/stop_reason_analysis.csv", system=system,
                    unit="%", numerator=count, denominator=n, denominator_definition="All unique question_id", statistical_method="proportion")
        good = int(row["good_count"])
        add("D_stopping", "false_good_rate", 100 * float(row["false_good_rate"]) if good else None, "tables/false_good_analysis.csv", system=system, unit="%",
            numerator=int(row["false_good_count"]), denominator=good, denominator_definition="Good stops in this system", statistical_method="conditional proportion",
            notes="No significance test of the rate difference; eligible Good subsets differ. Blank for RAG, not zero.")
        timing = maps["timing_analysis"][system]
        for field in ("average_postprocess_wall_seconds", "average_postprocess_processing_seconds", "p50_postprocess_wall_seconds", "p90_postprocess_wall_seconds",
                      "common_successful_combined_wall_estimate_seconds"):
            combined = field.startswith("common_successful")
            denominator = int(timing["common_successful_samples"]) if combined else n
            add("E_cost", field, float(timing[field]), "tables/timing_analysis.csv", system=system, unit="s/question", population_n=denominator,
                denominator=denominator, denominator_definition="The same common-success question_id across all systems" if combined else "All unique question_id; errors retained",
                statistical_method="linear sample quantile of extra wall time" if field.startswith(("p50", "p90")) else "arithmetic mean",
                notes="Historical initial successful request + saved postprocess wall; estimate, not same-run online latency." if combined else "Extra postprocessing only; zero for cached RAG is not zero initial inference time.")
    for status, stat, version in (("official_reproduction_pending", official_em, source_numpy), ("local_replication_pending", local_em, np.__version__)):
        add("F_em_bootstrap_discrepancy", "em_difference_pp", stat["delta_percentage_points"],
            ARCHIVE.name + "::" + PREFIX + "results/paired_statistics.json" if status.startswith("official") else ARCHIVE.name + "::" + PREFIX + "code/compute_metrics.py::paired_stats(exact_match)",
            left_system="sft", right_system="ppo275", unit="pp", denominator=n, denominator_definition="Same paired question_id; normalized exact-match flags",
            ci95_low=stat["paired_bootstrap_95_percentage_points"][0], ci95_high=stat["paired_bootstrap_95_percentage_points"][1],
            ci_method="paired percentile Bootstrap 95%", statistical_method="original multinomial resampling implementation",
            bootstrap_replicates=stat["bootstrap_replicates"], bootstrap_seed=stat["bootstrap_seed"], numpy_version=version, status=status,
            interpretation="Point estimate and exact McNemar p agree; the lower bootstrap endpoint remains unconfirmed across environments.",
            notes="Source and local bootstrap intervals are recorded with their NumPy versions.")
    add("F_em_bootstrap_discrepancy", "em_mcnemar_exact_two_sided_p", official_em["mcnemar_exact_two_sided_p"], ARCHIVE.name + "::" + PREFIX + "results/paired_statistics.json",
        left_system="sft", right_system="ppo275", unit="p-value", statistical_method="exact two-sided McNemar; unadjusted", interpretation="不显著")
    overall = maps["overall_metrics"]
    sft, ppo = overall["sft"], overall["ppo275"]
    contrasts = (
        ("extra_corrected_count", int(maps['correction_effects']['ppo275']['corrected_count']) - int(maps['correction_effects']['sft']['corrected_count']), "questions", "tables/correction_effects.csv", "Difference of corrected counts against the shared RAG baseline, not direct paired Wins."),
        ("extra_damaged_count", int(maps['correction_effects']['ppo275']['damaged_count']) - int(maps['correction_effects']['sft']['damaged_count']), "questions", "tables/correction_effects.csv", "Difference of damaged counts against the shared RAG baseline, not direct paired Losses."),
        ("extra_total_revisions", int(ppo['total_revisions']) - int(sft['total_revisions']), "revisions", "tables/overall_metrics.csv", "PPO minus SFT."),
        ("relative_revision_increase", 100 * (int(ppo['total_revisions']) / int(sft['total_revisions']) - 1), "%", "tables/overall_metrics.csv", "Relative to SFT total revisions; not percentage points."),
        ("extra_postprocess_wall_seconds", float(ppo['average_postprocess_wall_seconds']) - float(sft['average_postprocess_wall_seconds']), "s/question", "tables/overall_metrics.csv", "Difference of all-question mean extra postprocess wall time."),
        ("relative_postprocess_wall_increase", 100 * (float(ppo['average_postprocess_wall_seconds']) / float(sft['average_postprocess_wall_seconds']) - 1), "%", "tables/overall_metrics.csv", "Relative to SFT mean extra wall time; not percentage points."),
        ("false_good_rate_difference_pp", 100 * (float(maps['false_good_analysis']['ppo275']['false_good_rate']) - float(maps['false_good_analysis']['sft']['false_good_rate'])), "pp", "tables/false_good_analysis.csv", "Descriptive difference of conditional rates over different Good subsets; no significance claim."),
        ("em_net_correct_gain", int(ppo['exact_match_count']) - int(sft['exact_match_count']), "questions", "tables/overall_metrics.csv", "PPO minus SFT normalized exact-match count."),
    )
    for metric, value, unit, source, note in contrasts:
        fraction = {}
        if metric == "relative_revision_increase":
            fraction = {"numerator": int(ppo["total_revisions"]) - int(sft["total_revisions"]), "denominator": int(sft["total_revisions"]), "denominator_definition": "SFT total revisions"}
        elif metric == "relative_postprocess_wall_increase":
            fraction = {"numerator": float(ppo["average_postprocess_wall_seconds"]) - float(sft["average_postprocess_wall_seconds"]), "denominator": float(sft["average_postprocess_wall_seconds"]), "denominator_definition": "SFT mean extra postprocess wall time (s/question)"}
        elif metric == "false_good_rate_difference_pp":
            fraction = {"denominator_definition": f"SFT Good={maps['false_good_analysis']['sft']['good_count']}; PPO Good={maps['false_good_analysis']['ppo275']['good_count']}; no shared conditional denominator"}
        add("G_derived_contrasts", metric, value, source, left_system="sft", right_system="ppo275", unit=unit, statistical_method="arithmetic contrast", status="descriptive", notes=note, **fraction)
    assert len({(row["section"], row["system"], row["left_system"], row["right_system"], row["metric"], row["status"]) for row in rows}) == len(rows)
    return rows


def pct(value, digits=4):
    return f"{100 * float(value):.{digits}f}%"


def ci(row, metric):
    return "[" + ", ".join(pct(row[metric + suffix]) for suffix in ("_wilson95_low", "_wilson95_high")) + "]"


def write_new(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text.rstrip() + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"FILE {path} | bytes={path.stat().st_size}")


def render_documents(data, maps, meta, source_numpy, official_em, local_em, master):
    n = meta["n"]
    overall, timing, correction = (maps[name] for name in ("overall_metrics", "timing_analysis", "correction_effects"))
    common_n = int(timing["baseline"]["common_successful_samples"])
    paired = {(row["left_system"], row["right_system"]): row for row in data["paired_comparison"]}
    derived = {row["metric"]: row["value"] for row in master if row["section"] == "G_derived_contrasts"}
    ppo_meta = meta["models"]["ppo275"]
    wrong_n = int(correction["sft"]["initial_wrong_count"])
    specifications = (
        ("Test Samples", "test_samples", "题；全部唯一 question_id", "count"),
        ("Correct Count", "correct_count", f"题；总体 {n}", "count"),
        ("Accuracy", "accuracy", f"%；分母 {n}", "rate"),
        ("Accuracy 95% Wilson CI", "accuracy", f"%；分母 {n}；双侧 Wilson", "ci"),
        ("Exact Match Count（补充）", "exact_match_count", f"题；总体 {n}", "count"),
        ("Exact Match（EM）", "exact_match", f"%；分母 {n}", "rate"),
        ("EM 95% Wilson CI", "exact_match", f"%；分母 {n}；双侧 Wilson", "ci"),
        ("Error Count", "error_count", f"流程异常题数；总体 {n}", "count"),
        ("Average Revisions", "average_revisions", f"revisions/question；分母 {n}", "mean"),
        ("Total Revisions", "total_revisions", f"revisions；覆盖 {n} 题", "count"),
        ("Revised Questions", "revised_questions", f"至少修正一次的题数；总体 {n}", "count"),
        ("Total Critiques", "total_critiques", f"critiques；覆盖 {n} 题", "count"),
        ("Average Postprocess Wall Time", "average_postprocess_wall_seconds", f"s/question；分母 {n}", "mean"),
        ("Average Postprocess Processing Time", "average_postprocess_processing_seconds", f"s/question；分母 {n}", "mean"),
    )
    def formatted(row, key, kind):
        if kind == "ci":
            return ci(row, key)
        if kind == "rate":
            return pct(row[key])
        return str(int(row[key])) if kind == "count" else f"{float(row[key]):.6f}"
    overall_table = table(["指标", "单位、分母或统计方法", *LABELS.values()],
        [[name, unit, *[formatted(overall[s], key, kind) for s in SYSTEMS]] for name, key, unit, kind in specifications])
    pair_table = table(["比较（后者−前者）", "Wins", "Losses", "Both Correct", "Both Wrong", "Net Correct Gain", "Accuracy Difference（pp）", "Paired Bootstrap 95% CI（pp）", "Exact McNemar p", "判读"],
        [[f"{LABELS[left]} → {LABELS[right]}", *[row[key] for key in ("wins", "losses", "both_correct", "both_wrong", "net_correct_gain")],
          f"{float(row['accuracy_difference_pp']):+.6f}",
          f"[{float(row['paired_bootstrap95_low_pp']):.6f}, {float(row['paired_bootstrap95_high_pp']):.6f}]",
          f"{float(row['mcnemar_exact_two_sided_p']):.12g}", "显著提高（未校正 p）" if float(row["mcnemar_exact_two_sided_p"]) < ALPHA else "数值改善，不显著"]
         for (left, right), row in paired.items()])
    correction_names = (
        ("Initial Wrong → Final Correct", "initial_wrong_to_final_correct"),
        ("Initial Wrong → Final Wrong", "initial_wrong_to_final_wrong"),
        ("Initial Correct → Final Correct", "initial_correct_to_final_correct"),
        ("Initial Correct → Final Wrong", "initial_correct_to_final_wrong"),
        ("Corrected Count", "corrected_count"), ("Damaged Count", "damaged_count"),
        ("Net Improvement", "net_improvement"), ("Correction Success Rate", "correction_success_rate"),
    )
    correction_table = table(["指标", "单位与分母", LABELS["sft"], LABELS["ppo275"]],
        [[title, f"%；分母为所有初始错误题 {wrong_n}" if key == "correction_success_rate" else f"题；总体 {n}",
          *[pct(correction[s][key]) if key == "correction_success_rate" else correction[s][key] for s in ("sft", "ppo275")]]
         for title, key in correction_names])
    distribution_table = table(["系统", *[f"{revision} 次修正：题数 / {n}（比例）" for revision in range(4)]],
        [[LABELS[system], *[f"{count}/{n}（{100 * count / n:.4f}%）" for count in
           [next((int(row["n"]) for row in data["revision_distribution"] if row["system"] == system and int(row["revisions"]) == revision), 0) for revision in range(4)]]]
         for system in SYSTEMS])
    stop_names = (("Good", "good_count"), ("False Good", "false_good_count"), ("False Good Rate", "false_good_rate"),
                  ("Repeated Answer", "repeated_answer_count"), ("Max Revisions", "max_revisions_count"),
                  ("Invalid Critic Output", "invalid_critic_output_count"), ("RAG 直接输出停止（补充）", "baseline_stop_count"))
    stop_rows = []
    for title, key in stop_names:
        values = []
        for system in SYSTEMS:
            row = maps["stop_reason_analysis"][system]
            if key == "false_good_rate":
                good = int(row["good_count"])
                values.append(f"{row['false_good_count']}/{good} = {pct(row[key])}" if good else "不适用（Good=0；CSV 留空）")
            elif key == "false_good_count":
                values.append(row[key])
            else:
                values.append(f"{row[key]}/{n}（{100 * int(row[key]) / n:.4f}%）")
        definition = "False Good / Good；各系统分母不同" if key == "false_good_rate" else (f"题数；总体 {n}，条件率见下一行" if key == "false_good_count" else f"题数 / 全部 {n} 题及占比")
        stop_rows.append([title, definition, *values])
    stop_table = table(["指标", "口径", *LABELS.values()], stop_rows)
    time_names = (
        ("Average Postprocess Wall Time", "average_postprocess_wall_seconds"),
        ("Average Postprocess Processing Time", "average_postprocess_processing_seconds"),
        ("P50 Postprocess Wall Time", "p50_postprocess_wall_seconds"),
        ("P90 Postprocess Wall Time", "p90_postprocess_wall_seconds"),
        ("Common Successful Combined Wall Estimate", "common_successful_combined_wall_estimate_seconds"),
    )
    time_table = table(["指标", "单位与样本口径", *LABELS.values()],
        [[title, f"s/question；同一组 {common_n} 个共同成功 ID；历史估计" if key.startswith("common_successful") else f"s/question；全部 {n} 题",
          *[f"{float(timing[s][key]):.6f}" for s in SYSTEMS]] for title, key in time_names])
    em_table = table(["PPO−SFT EM 差值区间来源", "NumPy 版本", "Paired Bootstrap 95% CI（pp）", "用途"],
        [["正式交接包原值", source_numpy, str(official_em["paired_bootstrap_95_percentage_points"]), "原始环境统计"],
         ["本地运行原始 paired_stats", np.__version__, str(local_em["paired_bootstrap_95_percentage_points"]), "仅作复现差异说明；不替换原值"]])
    sources = (
        f"本材料读取全部八个基础 CSV，并以正式压缩包 `{ARCHIVE.name}` 中的三系统逐题 results、完整 traces、eval/初始缓存、experiment metadata 及评分程序作来源核对。"
        "复用人员一的 parse_answer、score、make_tables、wilson 和 paired_stats；未执行训练、模型推理、案例导出、绘图或最终审计程序。",
        "基础数据：[overall_metrics.csv](../tables/overall_metrics.csv)、[paired_comparison.csv](../tables/paired_comparison.csv)、[correction_effects.csv](../tables/correction_effects.csv)、"
        "[revision_distribution.csv](../tables/revision_distribution.csv)、[stop_reason_analysis.csv](../tables/stop_reason_analysis.csv)、[timing_analysis.csv](../tables/timing_analysis.csv)、"
        "[false_good_analysis.csv](../tables/false_good_analysis.csv)、[case_comparison.csv](../cases/case_comparison.csv)。",
    )
    definitions = [
        f"主评测集为同一组 {n} 个唯一字符串 question_id。三个系统共用固定 Top-10 文档与 Qwen 初始回答缓存；SFT/PPO 最多修正 {meta['settings']['max_revisions']} 次、批判 {meta['settings']['max_critiques']} 次。总体比例以完整题集为分母。",
        "Accuracy：正式 relaxed_substring_yesno_v1。统一答案解析器取最后一个 Final Answer 标记；没有该标记时取最后非空行。评分先统一大小写、ASCII 标点、英文冠词及空白；非 yes/no 答案使用归一化字符串互含，yes/no 按词匹配，并排除规定的拒答短语。该指标采用归一化字符串匹配口径。",
        "EM：归一化预测与至少一个归一化参考完全一致，以归一化文本为匹配单位。Accuracy 和 EM 的比例分母均为主评测题数，两者区间均为双侧 Wilson 95% 边际区间，系统差异另用成对区间表示。",
        f"Error Count 为 status != success 的流程异常题数。按 Accuracy 计的错误答案数是 n−Correct Count，三系统依次为 {n-int(overall['baseline']['correct_count'])}、{n-int(overall['sft']['correct_count'])}、{n-int(overall['ppo275']['correct_count'])}；流程异常数分别为 {overall['baseline']['error_count']}/{overall['sft']['error_count']}/{overall['ppo275']['error_count']} 个。",
        f"配对比较均以相同 {n} 题对齐，方向为后者−前者。Wins=前者错/后者对，Losses=前者对/后者错；Net Correct Gain=Wins−Losses；Accuracy Difference=100×Net Gain/{n}，单位为 pp（百分点）。",
        f"成对 Bootstrap 为经验百分位 95% 区间，20,000 次、种子 {data['paired_comparison'][0]['bootstrap_seed']}。实现用每题 +1/−1/0 差值的多项分布计数等价重采样，按题级配对重采样。McNemar 为精确双侧检验；本汇总以双侧 α={ALPHA} 显示判读，p 值未经多重比较校正，属于当前固定运行的探索性题级比较。",
        f"修正效果以 baseline_correct 为共享初始基准。Corrected=初错→终对，Damaged=初对→终错，净改善=Corrected−Damaged。Correction Success Rate 的分母为所有 {wrong_n} 个初始错误题，。",
        f"0–3 次修正比例及各停止原因占比均用全部 {n} 题。修正三次的题数与 max_revisions 停止数是不同指标。False Good Rate=Good 且最终错误 / Good；RAG 未启用 Critic，Good=0，条件率留空并标记不适用。Good 表示接受判定，status=success 表示流程完成；答案正确性由评分规则衡量。",
        f"前四项时间都以全部 {n} 题计算，包括异常退出前的已记录成本；P50/P90 指额外后处理 Wall 的线性插值分位数。Wall 扣除轨迹落盘时间；Processing 另扣除已记录的限流、重试等待和失败请求耗时，包含模型服务与处理流程的记录成本。",
        f"组合 Wall 只使用三系统相同的 {common_n} 个 status=success ID，。对这些题逐题相加历史初始成功请求耗时与后处理 Wall，再求均值；全量 {n} 题的 Wall 均值单列统计。该指标为历史初始请求与本次后处理的组合估计。RAG 的初始请求时间单独计入。",
    ]
    comparison_text = (
        f"相对 Ordinary RAG，SFT Critic 净增加 {paired['baseline','sft']['net_correct_gain']} 道正确题，Accuracy 提高 {float(paired['baseline','sft']['accuracy_difference_pp']):.6f} pp；"
        f"PPO Critic 净增加 {paired['baseline','ppo275']['net_correct_gain']} 题、提高 {float(paired['baseline','ppo275']['accuracy_difference_pp']):.6f} pp。两组差值区间不跨零，精确 McNemar 未校正 p 均低于 {ALPHA}，"
        "在本次固定题集的题级配对比较中达到统计显著性。"
    )
    conclusions = [
        f"Ordinary RAG 的 Accuracy 为 {pct(overall['baseline']['accuracy'])}，EM 为 {pct(overall['baseline']['exact_match'])}，构成共享初始回答的基准表现。",
        comparison_text,
        f"PPO 相对 SFT 的 Accuracy 增加 {float(paired['sft','ppo275']['accuracy_difference_pp']):.6f} pp（净多 {paired['sft','ppo275']['net_correct_gain']} 题），"
        f"成对区间 [{float(paired['sft','ppo275']['paired_bootstrap95_low_pp']):.6f}, {float(paired['sft','ppo275']['paired_bootstrap95_high_pp']):.6f}] pp 跨零，"
        f"p={float(paired['sft','ppo275']['mcnemar_exact_two_sided_p']):.9g}。该差异在本次双侧检验中未达到显著性。",
        f"PPO 的 EM 相对 SFT 少 {abs(int(derived['em_net_correct_gain']))} 题，差值 {official_em['delta_percentage_points']:+.6f} pp，精确 McNemar p={official_em['mcnemar_exact_two_sided_p']:.9g}；。",
        f"以共享初始回答为基准，PPO 比 SFT 多改对 {derived['extra_corrected_count']} 题，也多损伤 {derived['extra_damaged_count']} 题，两者差仅 {int(derived['extra_corrected_count'])-int(derived['extra_damaged_count'])} 题。"
        "共享初始基准的修正差额与 SFT→PPO 的直接配对指标分别统计。",
        f"False Good 条件率由 SFT 的 {pct(maps['false_good_analysis']['sft']['false_good_rate'])} 降至 PPO 的 {pct(maps['false_good_analysis']['ppo275']['false_good_rate'])}，"
        f"变化为 {float(derived['false_good_rate_difference_pp']):+.6f} pp。两系统的 Good 子集不同，且本汇总未对该条件率差异作显著性检验，因此只作描述性解释。",
        f"PPO 相对 SFT 增加 {derived['extra_total_revisions']} 次修正（相对 SFT 总修正数 +{float(derived['relative_revision_increase']):.4f}%），"
        f"平均额外 Wall 增加 {float(derived['extra_postprocess_wall_seconds']):.6f} s/question（相对 SFT +{float(derived['relative_postprocess_wall_increase']):.4f}%）。修正次数、Accuracy 和时间开销共同刻画系统权衡。",
    ]
    em_note = (
        f"正式值与本地值均使用原始 paired_stats：default_rng(seed={official_em['bootstrap_seed']})，multinomial({n}, [wins/n, losses/n, 1−(wins+losses)/n], size={official_em['bootstrap_replicates']})，"
        "对净增比例取 2.5%/97.5% 分位数并转换为 pp。NumPy 版本信息来自原包 metadata/verification_report.json 与当前运行环境。"
        "原始环境与本地环境的 NumPy 版本及所得区间分别列示，正式统计采用原始交接区间。"
        "两种区间均跨零，点估计和精确 McNemar p 一致；Accuracy 的三组配对区间与 EM Wilson 区间保持原统计口径。"
    )
    limitations = [
        f"本评测为有标签 test_eval 的固定 {n} 题，评测使用固定 Top-10 检索文档；Kaggle 官方无标签测试预测属于独立流程。",
        f"PPO 为保存的 checkpoint-{ppo_meta['checkpoint_rollout_batches']}，对应 {ppo_meta['checkpoint_rollout_batches']} 个 rollout 批次、{ppo_meta['training_steps']} 次优化更新；该权重用于本次系统比较。",
        "SFT 使用 raw LLaMA NF4 + SFT LoRA，PPO 使用 BF16 合并 SFT 后再 NF4 + PPO LoRA。比较对象为上述两种实际模型部署配置。",
        "答案评测采用 Accuracy 与 EM 的字符串匹配定义；训练奖励采用独立指标。",
        "区间反映本次固定结果的题级重采样或比例不确定性。组合时间依据已记录的历史初始成功请求和后处理耗时估计。",
        "PPO−SFT 的补充 EM Bootstrap 区间按原始值及本地复算值分别列示。",
        f"既有 {len(data['case_comparison'])} 个案例为目的性选例，用于机制分析；其中 {sum(row['reference_support_in_top10']=='insufficient' for row in data['case_comparison'])} 例的参考事实缺乏固定 Top-10 的独立支持。案例分析依据固定检索文档与参考答案。",
    ]
    base_sections = [
        "## A. 三系统完整基础性能", overall_table,
        "## B. 系统间性能比较", f"每组均按同一批 {n} 个 question_id 配对；pp 为百分点。", pair_table,
        "## C. 批判修正效果", f"共享初始基准为 baseline_correct；初始错误 {wrong_n} 题、初始正确 {n-wrong_n} 题。", correction_table,
        "## D. 修正与停止行为", "### D1. 修正次数分布", distribution_table,
        "### D2. 停止原因与 False Good", stop_table,
        "RAG 直接输出初始答案，Critic 指标适用于两种批判修正系统。Good、重复、上限、无效输出的停止分布与修正次数分布分别解释。",
        "## E. 推理成本", time_table,
        f"前四项覆盖全部 {n} 题；最后一项严格使用同一组 {common_n} 个共同成功题。所有数值为保存的实验计时记录，本次 CPU 汇总脚本的运行时间不计入表中。",
        "## F. EM 配对 Bootstrap 跨环境比较", em_table, em_note,
    ]
    master_note = (
        f"独立总表：[metric_summary_master.csv](../tables/metric_summary_master.csv)，共 {len(master)} 行指标记录。采用长表，一行一个系统或一组比较的单项指标；"
        "value/ci95_low/ci95_high 的单位见 unit；百分比已乘 100，pp 表示百分点。population_n 为对应观察集合，"
        "numerator/denominator 仅在比例、均值或差值需明确分母时填写，计数指标不将 value 再除以 population_n。"
        "CSV 保留完整数值精度，本文比例及 Wilson 区间显示四位小数、时间及配对差值显示六位小数，四舍五入不改变源值。RAG 的 False Good Rate 为空值。"
        "system 的 baseline/sft/ppo275 分别对应三系统；EM 差值区间的原值与本地值通过 status 中的 official_reproduction_pending / local_replication_pending 区分，不能择值替换正式结果。"
    )
    summary = ["# Task 3 Person 2：综合实验指标汇总", "作者：孟振浩。用途：为任务四 Word 与任务五 PPT 提供独立、可引用的真实指标汇总。",
               *sources, master_note, *base_sections, "## G. 指标定义与统一分母", *[f"- {item}" for item in definitions],
               "## H. 实验结论", *[f"{i+1}. {item}" for i, item in enumerate(conclusions)],
               "## I. 实验限制", *[f"- {item}" for item in limitations],
               f"汇总环境：Python {platform.python_version()}、NumPy {np.__version__}，本地 CPU。原包成对统计环境记录为 NumPy {source_numpy}。",
               "本节汇总完整性能、配对统计及统计口径。"]
    write_new(WORK / "handoff/metric_summary.md", "\n\n".join(summary))
    gap_table = table(["系统", "Accuracy", "EM", "Accuracy−EM（pp）"],
                      [[LABELS[s], pct(overall[s]["accuracy"]), pct(overall[s]["exact_match"]),
                        f"{100 * (float(overall[s]['accuracy'])-float(overall[s]['exact_match'])):.6f}"] for s in SYSTEMS])
    case_table = table(["既有案例 ID", "既有主类别", "SFT：Acc/EM；修正/批判；停止", "PPO：Acc/EM；修正/批判；停止", "参考证据支持字段"],
        [[row["question_id"], row["primary_category"],
          f"{row['sft_accuracy']}/{row['sft_em']}；{row['sft_revision_count']}/{row['sft_critique_count']}；{row['sft_stop_reason']}",
          f"{row['ppo275_accuracy']}/{row['ppo275_em']}；{row['ppo275_revision_count']}/{row['ppo275_critique_count']}；{row['ppo275_stop_reason']}",
          "文档可支持" if row["reference_support_in_top10"] == "supported" else "证据不足"] for row in data["case_comparison"]])
    word_sections = []
    subsection = 0
    for content in base_sections:
        if content.startswith("## "):
            subsection += 1
            content = f"### 2.{subsection}. " + content.split(". ", 1)[1]
        elif content.startswith("### D1."):
            content = "#### 2.4.1. 修正次数分布"
        elif content.startswith("### D2."):
            content = "#### 2.4.2. 停止原因与 False Good"
        word_sections.append(content)
    assert subsection == 6
    word = ["# 可用于任务四 Word 的实验结果与分析", "作者：孟振浩；Task 3 Person 2 指标补充材料。",
            "## 1. 评测设置与统计口径",
            f"三系统在同一组 {n} 道有标签 test_eval 问题上进行比较，共享 Question、固定 Top-10 文档及初始回答缓存。"
            f"回答与修正模型为 {meta['qwen_model']}；SFT Critic 为 LLaMA-3.1-8B-Instruct + SFT LoRA；PPO Critic 为合并的 SFT 基座加保存的 checkpoint-{ppo_meta['checkpoint_rollout_batches']}。"
            "PPO 优化 Critic，未优化 Qwen。当前材料整理已完成的实验输出，不包含新训练或新推理。",
            *sources, master_note, *definitions,
            "## 2. 整体性能、成对差异与行为成本", *word_sections,
            "## 3. 准确率与严格匹配率的差异", gap_table,
            "Accuracy 的宽松字符串匹配与 EM 的归一化完全一致条件不同，因此不能把 Accuracy 数值直接解释为严格回答质量。"
            "PPO 的 Accuracy 点估计略高而 EM 低于 SFT，说明不同输出形式在两种字符串规则下会产生不同计分；仅凭这些分数不能判断每个答案的语义或引证是否可靠。",
            "## 4. 结果解释与已有案例参照", *conclusions,
            "以下仅引用已存在 case_comparison.csv 的题级字段，未重新提取案例或产生新的错误归因。它们有助于阅读总体纠错、损伤、Good 停止及重复停止现象，不是总体发生率样本。",
            case_table,
            "## 5. 可写入报告的结论",
            f"在本次固定 {n} 题上，SFT 与 PPO 批判修正系统均相对直接输出初始答案的 RAG 提高了正式 Accuracy。"
            f"PPO 相对 SFT 的净增仅 {paired['sft','ppo275']['net_correct_gain']} 题，差值区间跨零，不能认定 PPO 显著优于 SFT；"
            "其更低的 False Good 条件率与更高的修正、时间成本并存。报告应同时呈现改对与改错、宽松与严格评分，以及条件率分母和历史时间估计，"
            "避免以单一最高分或单一较低条件错误率替代完整比较。",
            "## 6. 实验限制与未决复现事项", *[f"- {item}" for item in limitations],
            f"原包 NumPy {source_numpy}；本次离线汇总 NumPy {np.__version__}。EM 差值 Bootstrap 的原值与本地值见上表；表中同时记录原始运行和本地复算的区间。",
            "配套：[机器可读总表](../tables/metric_summary_master.csv)、[指标汇总](metric_summary.md)、[PPT 关键数字](metric_summary_for_ppt.md)。"]
    write_new(WORK / "handoff/metric_summary_for_word.md", "\n\n".join(word))
    ppt_performance = table(["系统", f"Accuracy（正确数 / {n}）", "Accuracy Wilson 95% CI", f"EM（严格匹配数 / {n}）", "EM Wilson 95% CI", "流程异常数"],
        [[LABELS[s], f"{pct(overall[s]['accuracy'])}（{overall[s]['correct_count']}/{n}）", ci(overall[s], "accuracy"),
          f"{pct(overall[s]['exact_match'])}（{overall[s]['exact_match_count']}/{n}）", ci(overall[s], "exact_match"), overall[s]["error_count"]] for s in SYSTEMS])
    ppt_pairs = table(["配对比较", "Wins / Losses / Net", "Accuracy 差值（pp）", "配对 Bootstrap 95% CI（pp）", "精确 McNemar p", "结论"],
        [[f"{LABELS[l]} → {LABELS[r]}", f"{row['wins']} / {row['losses']} / {row['net_correct_gain']}", f"{float(row['accuracy_difference_pp']):+.6f}",
          f"[{float(row['paired_bootstrap95_low_pp']):.6f}, {float(row['paired_bootstrap95_high_pp']):.6f}]", f"{float(row['mcnemar_exact_two_sided_p']):.6g}",
          "显著提高（未校正）" if float(row["mcnemar_exact_two_sided_p"]) < ALPHA else "数值提高；不显著"] for (l, r), row in paired.items()])
    ppt_behavior = table(["系统", f"改对 / 改错（共享初始基准，n={n}）", f"纠错成功率（初错 {wrong_n} 题）", "False Good / Good", "False Good Rate", "总修正（revisions）/ 平均（revisions/question）"],
        [[LABELS[s], f"{correction[s]['corrected_count']} / {correction[s]['damaged_count']}", pct(correction[s]["correction_success_rate"]),
          f"{maps['false_good_analysis'][s]['false_good_count']} / {maps['false_good_analysis'][s]['good_count']}", pct(maps['false_good_analysis'][s]['false_good_rate']),
          f"{overall[s]['total_revisions']} / {float(overall[s]['average_revisions']):.6f}"] for s in ("sft", "ppo275")])
    ppt_time = table(["系统", f"额外 Wall 均值（{n}题）", f"额外 Processing 均值（{n}题）", f"P50 / P90 Wall（{n}题）", f"组合 Wall 估计（同 {common_n} 题）"],
        [[LABELS[s], f"{float(timing[s]['average_postprocess_wall_seconds']):.6f}", f"{float(timing[s]['average_postprocess_processing_seconds']):.6f}",
          f"{float(timing[s]['p50_postprocess_wall_seconds']):.6f} / {float(timing[s]['p90_postprocess_wall_seconds']):.6f}",
          f"{float(timing[s]['common_successful_combined_wall_estimate_seconds']):.6f}"] for s in SYSTEMS])
    ppt_em = table(["PPO−SFT EM 成对区间", "NumPy", "Bootstrap 95% CI（pp）", "状态"],
                   [[name, version, "[" + ", ".join(f"{value:.6f}" for value in stat["paired_bootstrap_95_percentage_points"]) + "]", "对应环境计算结果"]
                    for name, version, stat in (("原包保存值", source_numpy, official_em), ("本地复算值", np.__version__, local_em))])
    ppt = ["# 任务五 PPT：实验指标关键数字", f"主评测集：同一组 {n} 个唯一 question_id；有标签 test_eval。",
           "## 1. 基础性能", ppt_performance,
           "## 2. 成对比较", ppt_pairs,
           f"判读口径：精确双侧 McNemar 未校正 p<{ALPHA}；三组均按同题配对。Bootstrap 20,000 次、种子 {official_em['bootstrap_seed']}。"
           "显著性仅针对当前固定运行的题级比较。PPO−SFT 的 Accuracy 区间跨零，该差异未达到统计显著性。",
           "## 3. 修正收益与停止判断", ppt_behavior,
           f"相对共享初始基准，PPO 比 SFT 多改对 {derived['extra_corrected_count']} 题，也多损伤 {derived['extra_damaged_count']} 题，净多 {paired['sft','ppo275']['net_correct_gain']} 题；SFT→PPO 的直接配对指标单独列示。"
           f"False Good Rate 描述性变化 {float(derived['false_good_rate_difference_pp']):+.6f} pp；两系统的 Good 子集分别作为条件率分母。",
           "## 4. 时间与修正成本", "下表所有时间单位均为 **s/question**；P50/P90 指额外后处理 Wall。", ppt_time,
           f"PPO 比 SFT 多 {derived['extra_total_revisions']} 次修正（+{float(derived['relative_revision_increase']):.2f}%），平均额外 Wall 多 {float(derived['extra_postprocess_wall_seconds']):.6f} s/question（+{float(derived['relative_postprocess_wall_increase']):.2f}%）。",
           "## 5. 实验设置与统计口径",
           f"- RAG 初始请求耗时单独计入。组合 Wall 是历史初始成功请求 + 保存的后处理估计，严格使用同一组 {common_n} 个流程共同成功 ID，反映历史组合处理时间。",
           f"- checkpoint-{ppo_meta['checkpoint_rollout_batches']} 对应 {ppo_meta['training_steps']} 次优化更新，PPO 优化 Critic 参数。",
           f"- 数据来自有标签 test_eval；Accuracy 按 {meta['scoring_standard']}，EM 按归一化严格匹配。流程异常、Good 接受状态与答案匹配分别统计。",
           "- 统计对象为固定评测记录及对应部署配置，评分采用归一化字符串匹配。",
           f"- PPO−SFT EM 的点估计 {official_em['delta_percentage_points']:+.6f} pp（少 {abs(official_em['net_correct_gain'])} 题），p={official_em['mcnemar_exact_two_sided_p']:.6g}。成对 Bootstrap 区间如下。",
           ppt_em, "两种区间均跨零；两次计算采用相同重采样实现、次数和种子，环境版本分别列示。正式统计采用原始区间，Accuracy 与 EM Wilson 区间独立计算。",
           "完整分布、分母和定义见 [metric_summary.md](metric_summary.md)；报告正文见 [metric_summary_for_word.md](metric_summary_for_word.md)；机器可读数据见 [metric_summary_master.csv](../tables/metric_summary_master.csv)。"]
    write_new(WORK / "handoff/metric_summary_for_ppt.md", "\n\n".join(ppt))


def main():
    assert as_bool("False") is False and as_bool("0") is False
    assert pct(0.5) == "50.0000%"
    data, maps, meta, source_numpy, official_em, local_em = load_metrics()
    master = build_master(data, maps, meta, source_numpy, official_em, local_em)
    absent = next(row for row in master if row["system"] == "baseline" and row["metric"] == "false_good_rate")
    assert absent["value"] == "" and absent["denominator"] == 0 and absent["status"] == "not_applicable"
    assert len([row for row in master if row["section"] == "D_revisions"]) == 3 * 4 * 2
    destination = WORK / "tables/metric_summary_master.csv"
    temporary = destination.with_suffix(".csv.tmp")
    original.csv_file(temporary, master)
    temporary.replace(destination)
    print(f"FILE {destination} | rows={len(master)} | bytes={destination.stat().st_size}")
    render_documents(data, maps, meta, source_numpy, official_em, local_em, master)
    for system in SYSTEMS:
        row = maps["overall_metrics"][system]
        print(f"METRIC {LABELS[system]}: N={row['test_samples']}; correct={row['correct_count']}; Accuracy={pct(row['accuracy'],6)}; EM={pct(row['exact_match'],6)}; Error Count={row['error_count']}; extra Wall={float(row['average_postprocess_wall_seconds']):.6f} s/question")
    for row in data["paired_comparison"]:
        print(f"PAIRED {row['left_system']}->{row['right_system']}: delta={float(row['accuracy_difference_pp']):+.6f} pp; CI=[{float(row['paired_bootstrap95_low_pp']):.6f}, {float(row['paired_bootstrap95_high_pp']):.6f}] pp; p={float(row['mcnemar_exact_two_sided_p']):.12g}")
    print(f"EM BOOTSTRAP PENDING: official NumPy {source_numpy}: {official_em['paired_bootstrap_95_percentage_points']}; local NumPy {np.__version__}: {local_em['paired_bootstrap_95_percentage_points']}. Official value preserved.")


if __name__ == "__main__":
    main()

