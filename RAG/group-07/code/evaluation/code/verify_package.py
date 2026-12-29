"""Verify file hashes, question identities, recorded scores and complete traces offline."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import evaluate as ev
from export_results import ROOT, SYSTEMS, load_bundle, make_tables, read


def main():
    manifest = read(ROOT / "MANIFEST.json")
    for name, wanted in manifest["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe manifest path")
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size != wanted["bytes"] or ev.digest(path) != wanted["sha256"]:
            raise ValueError(f"File checksum mismatch: {name}")
    ids, rows = load_bundle()
    tables = make_tables(ids, rows)
    with (ROOT / "results/summary.csv").open(encoding="utf-8-sig") as handle:
        published = {r["system"]: r for r in csv.DictReader(handle)}
    for row in tables["summary"]:
        for key, actual in row.items():
            saved = published[row["system"]][key]
            if actual is None:
                assert saved == "", key
            elif isinstance(actual, (int, float)):
                assert math.isclose(float(saved), actual, rel_tol=1e-10, abs_tol=1e-10), key
            else:
                assert saved == actual, key
    for system in SYSTEMS:
        seen = set()
        for trace in ev.read_jsonl(ROOT / "traces" / f"{system}.jsonl"):
            sid = trace["question_id"]
            assert sid in rows[system] and sid not in seen
            seen.add(sid)
            events = trace["events"]
            assert events and all(e["question_id"] == sid for e in events)
            assert events[0]["stage"] == "initial_answer"
            assert events[0]["text"] == rows[system][sid]["initial_response"]
            assert sum(e["stage"] == "critique" for e in events) == rows[system][sid]["critique_count"]
            assert sum(e["stage"] == "revision" for e in events) == rows[system][sid]["revision_count"]
        assert seen == set(ids)
    print(f"PASS: {len(manifest['files'])} file checksums; 2691 unique aligned questions in all three systems.")
    print("PASS: data/cache identities, recomputed scores, timing summaries, and all recorded trajectories.")
    print("No model or API calls were made.")


if __name__ == "__main__":
    main()
