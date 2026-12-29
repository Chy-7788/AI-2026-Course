"""Pilot first. Full prediction requires an explicit command-line confirmation."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import uuid
from zipfile import ZipFile

from frozen_protocol import BASE_URL, INITIAL_SETTINGS, MODEL, PROCESSED, ROOT, initial_messages, parse_answer, protocol
from qwen_generator_client import QwenGeneratorClient, QwenRequestError
from submission_validation import EXPECTED_ROWS, load_inputs, require, validate_answer, validate_outputs, write_validation_result


OUTPUT = Path(__file__).resolve().parent
PILOT_SIZE = 20
SAMPLING_SEED = "rag3-pilot-20261102-v1"
TOKEN_ALLOWANCE = 1.10
TIME_ALLOWANCE = 1.20


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, prefix=".pending-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def process_lease(path):
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("Another prediction process owns this output directory") from None
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def verified_inputs():
    template_path, test_path = ROOT / "rag/sample_submission.csv", ROOT / "rag/test.json"
    template, mapping = load_inputs(template_path, test_path)
    with ZipFile(PROCESSED, "r") as archive:
        with archive.open("processed_data/official_test.jsonl") as handle:
            normalized = {}
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    qid = str(row["sample_id"])
                    require(qid not in normalized, "Duplicate normalized official ID")
                    normalized[qid] = row
        require(set(normalized) == set(mapping), "Normalized official IDs disagree")
        for qid, item in mapping.items():
            original = normalized[qid]
            docs = [{key: doc[key] for key in ("rank", "doc_id", "title", "text")} for doc in original["ctxs"]]
            require(item["question"] == original["question"] and item["documents"] == docs, f"Fixed retrieval alignment mismatch: {qid}")
            require(original["split"] == "official_test" and not original.get("answers") and not original.get("rationale"), "Official input contains unexpected labels")
        require(json.loads(archive.read("demos.json")) == json.loads((ROOT / "rag/demos.json").read_text(encoding="utf-8")), "Demonstration file mismatch")
        initial_source_hash = hashlib.sha256(archive.read("siliconflow_initial_rag.py")).hexdigest()
    contract = {
        "input_sha256": {path.name: digest(path) for path in (template_path, test_path, ROOT / "rag/demos.json")},
        "model": MODEL, "base_url": BASE_URL, "decoding": dict(INITIAL_SETTINGS),
        "initial_source_sha256": initial_source_hash,
        "answer_parser_source_sha256": protocol().metadata["inference_code_sha256"]["evaluate.py"],
        "pipeline": "ordinary_rag_single_pass", "demos_used": False,
        "backend_effective_parameters_independently_observable": False,
    }
    return template, mapping, contract


def question_structure(question):
    text = question.casefold()
    if re.match(r"^(is|are|was|were|did|do|does|has|have|can)\b", text):
        return "yes_no"
    if re.search(r"\b(older|younger|earlier|later|longer|more|less|first|before|after)\b", text):
        return "comparison"
    if re.match(r"^(when|where)\b", text) or re.search(r"\b(what|which) (year|date|city|country|nationality)\b", text):
        return "time_place"
    if re.match(r"^(who|whose)\b", text):
        return "entity_chain"
    return "other_what_which_how"


def select_pilot(template, mapping):
    ordered = sorted(mapping, key=lambda sid: (len(mapping[sid]["question"]), int(sid)))
    quartiles = {sid: min(3, rank * 4 // len(ordered)) for rank, sid in enumerate(ordered)}
    features = {sid: {"submission_id": sid, "question_id": mapping[sid]["question_id"],
                      "question_length": len(mapping[sid]["question"]), "length_quartile": quartiles[sid],
                      "structure": question_structure(mapping[sid]["question"])} for sid in mapping}
    groups = defaultdict(list)
    for sid, row in features.items():
        groups[(row["length_quartile"], row["structure"])].append(sid)
    priority = lambda sid: hashlib.sha256((SAMPLING_SEED + "|" + sid).encode()).hexdigest()
    selected = {min(ids, key=priority) for _, ids in sorted(groups.items())}
    require(len(selected) <= PILOT_SIZE, "Pilot stratum count exceeds 20")
    while len(selected) < PILOT_SIZE:
        length_counts = Counter(features[sid]["length_quartile"] for sid in selected)
        type_counts = Counter(features[sid]["structure"] for sid in selected)
        sid = min((sid for sid in mapping if sid not in selected), key=lambda sid: (
            length_counts[features[sid]["length_quartile"]], type_counts[features[sid]["structure"]], priority(sid)))
        selected.add(sid)
    rows = [features[row["id"]] for row in template if row["id"] in selected]
    require(len(rows) == PILOT_SIZE and len({row["submission_id"] for row in rows}) == PILOT_SIZE, "Pilot must contain 20 distinct questions")
    return {"sampling_seed": SAMPLING_SEED, "procedure": "Four question-length rank quartiles by five structural groups; SHA256 tie-breaking; deterministic balanced fill for empty strata", "selected": rows}


def prediction(client, sid, item):
    record = {"submission_id": sid, "question_id": item["question_id"], "question": item["question"],
              "retrieved_document_ids": [doc["doc_id"] for doc in item["documents"]],
              "initial_answer": None, "final_answer": None, "input_tokens": None, "output_tokens": None,
              "inference_time": None, "request_status": "failed", "model": MODEL,
              "pipeline": "ordinary_rag_single_pass", "generation_parameters": dict(INITIAL_SETTINGS)}
    try:
        example = {"question_id": item["question_id"], "question": item["question"], "ctxs": item["documents"]}
        result = client.generate_initial(example, submission_id=sid)
        usage = result["usage"] or {}
        record.update(initial_answer=result["text"], final_answer=result["answer"], input_tokens=usage.get("prompt_tokens"),
                      output_tokens=usage.get("completion_tokens"), inference_time=result.get("cached_request_seconds", result["seconds"]),
                      response_model=result["response_model"], api_usage=usage, cache_hit=result["cache_hit"],
                      current_http_attempts=result["timing"]["http_attempt_count"], current_retries=result["timing"]["retry_count"],
                      request_sha256=result["request_sha256"], fingerprints=result["fingerprints"],
                      answer_parse_method=result["parse_method"], finish_reason=result["finish_reason"],
                      timing=result.get("cached_timing", result["timing"]), origin_run_id=result.get("origin_run_id"),
                      used_by_run_id=client.run_id)
        validate_answer(record["final_answer"], sid)
        require(all(type(record[key]) is int and record[key] >= 0 for key in ("input_tokens", "output_tokens")), "API did not report usable token counts")
        require(not (result["finish_reason"] == "length" and result["parse_method"] != "final_answer_marker"), "Truncated output lacks a final-answer marker")
        record["request_status"] = "success"
    except Exception as error:
        record["error_type"] = type(error).__name__
        if isinstance(error, QwenRequestError):
            record["current_http_attempts"] = error.call_timing["http_attempt_count"]
            record["current_retries"] = error.call_timing["retry_count"]
            record["request_status"] = "api_failed"
        else:
            record["request_status"] = "invalid_or_incomplete"
    return record


def estimates(records, elapsed, concurrency, rpm, tpm, events):
    valid = [row for row in records if row["request_status"] == "success"]
    measured = [row for row in records if type(row.get("input_tokens")) is int and type(row.get("output_tokens")) is int]
    require(measured, "No reported token usage; estimation is unavailable")
    count = len(measured)
    inputs = sum(row["input_tokens"] for row in measured)
    outputs = sum(row["output_tokens"] for row in measured)
    totals = {"pilot_questions": len(records), "valid_predictions": len(valid), "failed_questions": len(records) - len(valid), "token_measurement_questions": count,
              "input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs,
              "average_input_tokens": inputs / count, "average_output_tokens": outputs / count,
              "mean_inference_seconds": sum(row["inference_time"] for row in measured) / count,
              "pilot_wall_seconds": elapsed, "concurrency": concurrency,
              "estimated_full_input_tokens": inputs / count * EXPECTED_ROWS,
              "estimated_full_output_tokens": outputs / count * EXPECTED_ROWS}
    totals["token_allowance_factor"] = TOKEN_ALLOWANCE
    totals["budget_input_tokens"] = math.ceil(totals["estimated_full_input_tokens"] * TOKEN_ALLOWANCE)
    totals["budget_output_tokens"] = math.ceil(totals["estimated_full_output_tokens"] * TOKEN_ALLOWANCE)
    empirical_seconds = elapsed / len(records) * EXPECTED_ROWS
    rate_floor = max(EXPECTED_ROWS / rpm * 60, (totals["estimated_full_input_tokens"] + totals["estimated_full_output_tokens"]) / tpm * 60)
    totals["estimated_full_wall_seconds"] = max(empirical_seconds, rate_floor)
    totals["time_allowance_factor"] = TIME_ALLOWANCE
    totals["budget_wall_seconds"] = totals["estimated_full_wall_seconds"] * TIME_ALLOWANCE
    totals["failed_api_requests"] = sum(row["status"] == "failed_attempt" for row in events)
    totals["http_attempts"] = sum(row["status"] in {"success", "failed_attempt"} for row in events)
    totals["retried_api_requests"] = sum((row["status"] == "failed_attempt" and row["attempt"] > 1) or (row["status"] == "success" and row["timing"]["http_attempt_count"] > 1) for row in events)
    totals["reported_transaction_input_tokens"] = sum((row.get("usage") or {}).get("prompt_tokens", 0) for row in events)
    totals["reported_transaction_output_tokens"] = sum((row.get("usage") or {}).get("completion_tokens", 0) for row in events)
    totals["failed_attempts_without_usage"] = sum(row["status"] == "failed_attempt" and row.get("usage") is None for row in events)
    latencies = sorted(row["inference_time"] for row in measured)
    def quantile(probability):
        position = (len(latencies) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(latencies) - 1)
        return latencies[lower] + (latencies[upper] - latencies[lower]) * (position - lower)
    totals["p50_inference_seconds"], totals["p90_inference_seconds"] = quantile(.5), quantile(.9)
    totals["maximum_inference_seconds"] = max(latencies)
    totals["finish_reason_counts"] = dict(Counter(row.get("finish_reason") for row in measured))
    totals["answer_parser_counts"] = dict(Counter(row.get("answer_parse_method") for row in measured))
    totals["refusal_like_answer_count"] = sum(row["final_answer"].strip().casefold() in {"not provided", "cannot determine", "insufficient information", "not mentioned", "unknown"} for row in measured if isinstance(row.get("final_answer"), str))
    totals["estimated_full_wall_hours"] = totals["estimated_full_wall_seconds"] / 3600
    totals["budget_wall_hours"] = totals["budget_wall_seconds"] / 3600
    totals["pricing"] = {"status": "not_independently_verified", "input_price_per_million": None, "output_price_per_million": None,
                         "cost_formula": "(budget_input_tokens * input_price_per_million + budget_output_tokens * output_price_per_million) / 1000000",
                         "estimated_currency_cost": None}
    price_file = OUTPUT / "siliconflow_pricing.json"
    if price_file.is_file():
        pricing = json.loads(price_file.read_text(encoding="utf-8"))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(pricing["verified_at"])).total_seconds() if pricing.get("verified_at") else float("inf")
        if pricing.get("verified") and pricing.get("model") == MODEL and 0 <= age <= 86400:
            totals["pricing"].update(pricing)
            totals["pricing"]["status"] = "current_official_public_price_verified"
            totals["pricing"]["estimated_currency_cost"] = (totals["budget_input_tokens"] * pricing["input_price_per_million"] + totals["budget_output_tokens"] * pricing["output_price_per_million"]) / 1000000
            totals["pricing"]["pilot_estimated_currency_cost"] = (totals["reported_transaction_input_tokens"] * pricing["input_price_per_million"] + totals["reported_transaction_output_tokens"] * pricing["output_price_per_million"]) / 1000000
    totals["estimation_limit"] = "20-question engineering sample, no accuracy labels; token and time projections are approximate; retry/time margins are assumptions."
    return totals


def export_submission(template, mapping, records, output, *, unknown_ids=()):
    require(len(records) == len(template) == EXPECTED_ROWS, "Submission export requires every official prediction")
    by_id = {row["submission_id"]: row for row in records}
    require(set(by_id) == {row["id"] for row in template} and len(by_id) == EXPECTED_ROWS, "Prediction coverage is incomplete")
    unknown_ids = set(unknown_ids)
    require({sid for sid, row in by_id.items() if row["request_status"] != "success"} == unknown_ids,
            "Failed predictions prevent submission export without exact ID authorization")
    for sid in unknown_ids:
        by_id[sid] = {**by_id[sid], "submission_answer": "Unknown"}
    pending = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output, prefix=".submission-", suffix=".csv", delete=False) as handle:
            csv_path = Path(handle.name); pending.append(csv_path)
            writer = csv.writer(handle)
            writer.writerow(["id", "answer"])
            for row in template:
                sid = row["id"]
                writer.writerow([sid, "Unknown" if sid in unknown_ids else by_id[sid]["final_answer"]])
            handle.flush(); os.fsync(handle.fileno())
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output, prefix=".predictions-", suffix=".jsonl", delete=False) as handle:
            predictions_path = Path(handle.name); pending.append(predictions_path)
            for row in template:
                handle.write(canonical(by_id[row["id"]]) + "\n")
            handle.flush(); os.fsync(handle.fileno())
        validate_outputs(template, mapping, csv_path, predictions_path, unknown_ids=unknown_ids)
        os.replace(predictions_path, output / "submission_predictions.jsonl")
        os.replace(csv_path, output / "submission.csv")
        require(write_validation_result(ROOT / "rag/sample_submission.csv", ROOT / "rag/test.json", output / "submission.csv", output / "submission_predictions.jsonl", output / "submission_validation.md", unknown_ids=unknown_ids), "Final artifact validation failed")
    finally:
        for path in pending:
            if path.exists(): path.unlink()


def run(args):
    require(args.concurrency >= 1 and args.batch_size >= 1, "Concurrency and batch size must be positive")
    template, mapping, contract = verified_inputs()
    selection = select_pilot(template, mapping)
    pilot_dir = OUTPUT / "pilot_20"
    mode_dir = pilot_dir if args.mode == "pilot" else OUTPUT / "full_run"
    if args.mode == "full":
        require(args.confirm_full_run, "Full inference requires explicit --confirm-full-run after pilot approval")
        pilot = json.loads((pilot_dir / "checkpoint.json").read_text(encoding="utf-8"))
        require(pilot["contract"] == contract and pilot["complete"] and pilot["success_count"] == PILOT_SIZE, "A successful, matching 20-question pilot is required")
    chosen = [row["submission_id"] for row in selection["selected"]] if args.mode == "pilot" else [row["id"] for row in template]
    print(canonical({"mode": args.mode, "official_questions": len(mapping), "planned_questions": len(chosen),
                     "selected_ids": chosen if args.mode == "pilot" else None, "concurrency": args.concurrency,
                     "rpm": args.rpm, "tpm": args.tpm, "decoding": INITIAL_SETTINGS}), flush=True)
    if args.plan_only:
        print(canonical(selection), flush=True)
        return
    mode_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    checkpoint_path = mode_dir / "checkpoint.json"
    previous = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else None
    if previous:
        require(previous["contract"] == contract and previous["chosen_ids"] == chosen, "Resume contract differs; previous outputs preserved")
    records = {row["submission_id"]: row for row in previous["records"]} if previous else {}
    if args.mode == "full" and previous is None:
        records = {row["submission_id"]: dict(row) for row in pilot["records"] if row["request_status"] == "success"}
        require(len(records) == PILOT_SIZE, "All 20 successful pilot records must be available for reuse")
    for sid, row in records.items():
        require(sid in chosen and row["question"] == mapping[sid]["question"] and row["retrieved_document_ids"] == [doc["doc_id"] for doc in mapping[sid]["documents"]], "Checkpoint question mapping mismatch")
        if row["request_status"] == "success":
            validate_answer(row["final_answer"], sid)
            require(parse_answer(row["initial_answer"])[1] == row["final_answer"], "Checkpoint extraction mismatch")
    run_id = uuid.uuid4().hex
    history = list(previous.get("run_ids", [])) if previous else list(pilot.get("run_ids", [])) if args.mode == "full" else []
    history.append(run_id)
    previous_wall = previous.get("cumulative_wall_seconds", 0) if previous else pilot.get("cumulative_wall_seconds", 0) if args.mode == "full" else 0
    if args.mode == "full" and previous is None:
        for record in records.values():
            record.update(reused_from_pilot=True, used_by_run_id=run_id, current_http_attempts=0, current_retries=0)
    client = QwenGeneratorClient(OUTPUT / "rag_cache", requests_per_minute=args.rpm, tokens_per_minute=args.tpm, run_id=run_id)
    client._save(mode_dir / "selection.json", {"contract": contract, **selection})
    pending = [sid for sid in chosen if records.get(sid, {}).get("request_status") != "success"]
    print(canonical({"completed": len(records), "planned": len(chosen), "pending": len(pending), "reused_completed_predictions": len(records), "timestamp_utc": datetime.now(timezone.utc).isoformat()}), flush=True)

    def save(complete=False):
        state = {"contract": contract, "chosen_ids": chosen, "records": [records[sid] for sid in chosen if sid in records], "worker_pid": os.getpid(),
                 "run_ids": history, "complete": complete, "success_count": sum(row["request_status"] == "success" for row in records.values()),
                 "concurrency": args.concurrency, "batch_size": args.batch_size, "rpm": args.rpm, "tpm": args.tpm,
                 "cumulative_wall_seconds": previous_wall + time.perf_counter() - started,
                 "full_run_approval_required": args.mode == "pilot"}
        client._save(checkpoint_path, state)
        atomic_text(mode_dir / "predictions.jsonl", "".join(client._safe_json(row) + "\n" for row in state["records"]))
        return state

    try:
        save()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for start in range(0, len(pending), args.batch_size):
                tasks = {pool.submit(prediction, client, sid, mapping[sid]): sid for sid in pending[start:start + args.batch_size]}
                for future in as_completed(tasks):
                    row = future.result()
                    sid = row["submission_id"]
                    if records.get(sid, {}).get("request_status") != "success": records[sid] = row
                    if row["request_status"] != "success":
                        with (mode_dir / "failures.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
                            handle.write(client._safe_json({"run_id": run_id, **row}) + "\n")
                            handle.flush(); os.fsync(handle.fileno())
                    print(canonical({"completed": len(records), "planned": len(chosen), "submission_id": sid, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                     "status": row["request_status"], "input_tokens": row["input_tokens"],
                                     "output_tokens": row["output_tokens"], "inference_seconds": row["inference_time"]}), flush=True)
                save()
        state = save(complete=len(records) == len(chosen))
        event_file = client.cache_dir / "request_events.jsonl"
        events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        events = [event for event in events if event.get("run_id") in history]
        summary = estimates(state["records"], state["cumulative_wall_seconds"], args.concurrency, args.rpm, args.tpm, events)
        state["estimates"] = summary
        client._save(checkpoint_path, state)
        print(canonical({"pilot_or_run_results": summary}), flush=True)
        if args.mode == "pilot":
            print("PILOT STOP: no full inference, final submission, or submission validation report. Explicit approval is required.", flush=True)
        elif state["success_count"] == EXPECTED_ROWS:
            export_submission(template, mapping, state["records"], OUTPUT)
            print("FINAL SUBMISSION VALIDATED; manual Kaggle upload only.", flush=True)
        else:
            print("Incomplete predictions: no final submission generated.", flush=True)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--confirm-full-run", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--rpm", type=int, default=30)
    parser.add_argument("--tpm", type=int, default=45000)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 5 if args.mode == "pilot" else 50
    with process_lease(OUTPUT / ".prediction_run.lock"):
        run(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; completed caches and checkpoints are preserved.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(canonical({"status": "stopped", "error_type": type(error).__name__, "outputs_preserved": True}), file=sys.stderr)
        sys.exit(1)
