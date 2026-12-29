"""Recompute metrics and paired uncertainty offline; no API or GPU is used."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import evaluate as ev
from export_results import ROOT, export_tables, load_bundle, make_tables


def paired_stats(left, right, ids, field):
    import numpy as np
    wins = sum(not left[sid][field] and right[sid][field] for sid in ids)
    losses = sum(left[sid][field] and not right[sid][field] for sid in ids)
    same_right = sum(left[sid][field] and right[sid][field] for sid in ids)
    n, discordant = len(ids), wins + losses
    rng = np.random.default_rng(20261031)
    draws = rng.multinomial(n, [wins/n, losses/n, 1-discordant/n], size=20000)
    low, high = np.quantile((draws[:, 0]-draws[:, 1])/n, [.025, .975])
    p = min(1.0, 2*sum(math.comb(discordant, k) for k in range(min(wins, losses)+1))/(2**discordant)) if discordant else 1.0
    return {"n": n, "wins": wins, "losses": losses, "both_correct": same_right,
        "both_wrong": n-wins-losses-same_right, "net_correct_gain": wins-losses,
        "delta_percentage_points": 100*(wins-losses)/n,
        "paired_bootstrap_95_percentage_points": [100*float(low), 100*float(high)],
        "mcnemar_exact_two_sided_p": p, "bootstrap_replicates": 20000, "bootstrap_seed": 20261031,
        "note": "Exploratory question-resampling uncertainty for this fixed run; excludes API rerun variation and hardware/quantization confounding. P-values are unadjusted."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/recomputed")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Use a new output directory; do not overwrite packaged formal results")
    ids, rows = load_bundle()
    tables = make_tables(ids, rows)
    export_tables(args.output, tables)
    paired = {f"{left}_to_{right}": {"relaxed_accuracy": paired_stats(rows[left], rows[right], ids, "correct"),
        "exact_match": paired_stats(rows[left], rows[right], ids, "exact_match")}
        for left, right in (("baseline", "sft"), ("baseline", "ppo275"), ("sft", "ppo275"))}
    ev.write_json(args.output / "paired_statistics.json", paired)
    print(f"Recomputed all {len(ids)} questions: {args.output}")
    for row in tables["summary"]:
        print(row["system"], f"Accuracy={row['accuracy']:.4%}", f"EM={row['exact_match']:.4%}")


if __name__ == "__main__":
    main()
