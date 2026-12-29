"""Export one question's evidence, three answers, and complete recorded trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import evaluate as ev
from export_results import ROOT, SYSTEMS


def find(path, sid, key="question_id"):
    for row in ev.read_jsonl(path):
        if row[key] == sid:
            return row
    raise ValueError(f"Question ID {sid!r} not found in {Path(path).name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="sid")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"question_id": args.sid,
        "example": find(ROOT / "data/eval_2691.jsonl", args.sid, "sample_id"),
        "initial_cache": find(ROOT / "data/qwen_initial_2691.jsonl", args.sid, "id"), "systems": {}}
    for system in SYSTEMS:
        result["systems"][system] = {
            "result": find(ROOT / "results/systems" / system / "results.jsonl", args.sid),
            "trajectory": find(ROOT / "traces" / f"{system}.jsonl", args.sid)}
    output = args.output or ROOT / "analysis/cases" / f"{args.sid}.json"
    if output.resolve().is_relative_to(ROOT / "results"):
        parser.error("Do not overwrite packaged formal results")
    output.parent.mkdir(parents=True, exist_ok=True)
    ev.write_json(output, result)
    print(f"Exported recorded case: {output}")


if __name__ == "__main__":
    main()
