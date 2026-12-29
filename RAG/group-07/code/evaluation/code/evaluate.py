"""统一评测：读取数据和回答 → 按 ID 对齐 → 运行所选系统 → 提取答案
→ 用统一宽松标准评分 → 保存逐题结果、修正次数和耗时 → 输出汇总。

baseline 读取已有 Qwen 回答，无需模型/API；sft/ppo 从相同回答开始修正。
运行统一入口 run_evaluation.py；字段与计时见交付根目录 README.md。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
from pathlib import Path
import random
import re
import statistics
import string
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone

from timing import TIMING_STANDARD, InterruptedEvaluation, TimingLedger, TraceWriter, call_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data"
DEFAULT_CRITIC = Path(__file__).resolve().parent
SCHEMA_VERSION = 3
SCORING_STANDARD = "relaxed_substring_yesno_v1"
MAIN_METRIC_DESCRIPTION = "accuracy = relaxed substring/yes-no matching; runtime/format failures score zero"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize(text):
    text = "".join(c for c in str(text).lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def parse_answer(text):
    """Use task-one initial-answer extraction for ALL systems, including fallback."""
    matches = list(re.finditer(r"Final\s*Answer\s*:\s*(.+)", text, re.I))
    if matches:
        match = matches[-1]
        return text[:match.start()].strip(), match.group(1).strip().rstrip("."), "final_answer_marker"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return text.strip(), lines[-1].rstrip(".") if lines else "", "last_nonempty_line" if lines else "empty"


def score(answer, references):
    """所有系统共用：宽松匹配为主，严格 EM 为辅助；legacy 是兼容旧字段。"""
    prediction = normalize(answer)
    exact = bool(prediction) and any(prediction == normalize(r) for r in references)
    refusal = ("not provided", "cannot determine", "cannot be determined", "insufficient information",
               "no information", "indeterminate", "not mentioned", "unable to determine", "unknown")
    legacy = False
    if prediction and not any(term in str(answer).lower().strip() for term in refusal):
        for reference in references:
            target = normalize(reference)
            if target:
                legacy |= (target in prediction.split()) if target in ("yes", "no") else (
                    target in prediction or prediction in target)
    return {"exact_match": bool(exact), "relaxed_accuracy": bool(legacy), "legacy_accuracy": bool(legacy)}


def public_input(row):
    docs = row.get("ctxs", [])
    if len(docs) != 10:
        raise ValueError(f"{row.get('sample_id')}: expected exactly ten documents")
    safe = []
    for rank, doc in enumerate(docs, 1):
        if doc.get("rank") != rank:
            raise ValueError("Document ranks must remain 1..10 in their original order")
        safe.append({"rank": rank, "doc_id": str(doc["doc_id"]),
                     "title": doc["title"], "text": doc["text"]})
    # Explicit allowlist: no answers, rationale, has_answer, score or positive ranks.
    return {"id": str(row["sample_id"]), "question": row["question"], "ctxs": safe}


def load_inputs(data_path, initial_path):
    rows, logs = {}, {}
    for row in read_jsonl(data_path):
        sid = str(row["sample_id"])
        if sid in rows:
            raise ValueError(f"Duplicate data ID: {sid}")
        public_input(row)
        if row.get("split") != "test_eval" or not row.get("answers"):
            raise ValueError(f"{sid}: requires labelled held-out test_eval data")
        rows[sid] = row
    for record in read_jsonl(initial_path):
        sid = str(record["id"])
        if sid in logs:
            raise ValueError(f"Duplicate initial-answer ID: {sid}")
        logs[sid] = record
    if set(rows) != set(logs):
        raise ValueError(f"Data/cache ID mismatch: missing={len(set(rows)-set(logs))}, extra={len(set(logs)-set(rows))}")
    for sid, row in rows.items():
        record = logs[sid]
        safe = public_input(row)
        if record.get("split") != "test_eval" or record["question"] != row["question"]:
            raise ValueError(f"{sid}: question or split differs from initial-answer cache")
        if list(map(str, record["doc_ids"])) != [d["doc_id"] for d in safe["ctxs"]]:
            raise ValueError(f"{sid}: cached document IDs differ")
        truth = record["ground_truth"]
        if truth["answers"] != row["answers"] or truth.get("gold_rationale") != row.get("rationale"):
            raise ValueError(f"{sid}: source references differ from cached references")
        blocks = "\n\n".join(f"Document {d['rank']} (Title: {d['title'].strip()}):\n{d['text'].strip()}"
                              for d in safe["ctxs"])
        if not record["prompt"]["user_prompt"].startswith(blocks + "\n\nQuestion: " + row["question"]):
            raise ValueError(f"{sid}: cached prompt differs from original documents/question")
        if not record["initial_response"]["raw_output"].strip():
            raise ValueError(f"{sid}: empty cached answer")
        latency = record["inference_log"]["latency_sec"]
        if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{sid}: invalid historical latency")
    if not rows:
        raise ValueError("Empty evaluation set")
    return rows, logs


def select_ids(rows, limit=0, seed=123, ids_file=None):
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if ids_file:
        if limit:
            raise ValueError("Use either --ids-file or --limit")
        path = Path(ids_file)
        ids = json.loads(path.read_text()) if path.suffix == ".json" else path.read_text().splitlines()
        ids = [str(s).strip() for s in ids if str(s).strip()]
    else:
        ids = list(rows)
        if limit:
            ids = random.Random(seed).sample(ids, min(limit, len(ids)))
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(rows):
        raise ValueError("Selected IDs are empty, duplicated or absent from the test set")
    return ids


def parse_verdict(text, finish_reason="stop"):
    text = text.strip()
    if finish_reason == "length":
        return "Invalid", ""
    if text == "[Good]":
        return "Good", ""
    if text.startswith("[Bad]") and len(text[5:].split()) >= 4 and not re.search(r"\[(Good|Bad)\]", text[5:]):
        return "Bad", text[5:].strip()
    return "Invalid", ""


class RateLimitedAnswerer:
    """Serial token-window limiter around the handoff's retrying Qwen client."""
    def __init__(self, backend, max_tpm=45000, clock=time.perf_counter, sleep=time.sleep):
        self.backend, self.max_tpm = backend, max_tpm
        self.clock, self.sleep, self.history = clock, sleep, deque()

    def complete(self, messages, max_new_tokens):
        estimate = math.ceil(sum(len(m["content"]) for m in messages) / 3.8) + max_new_tokens
        if estimate > self.max_tpm:
            raise ValueError("One estimated Qwen request exceeds --max-tpm; adjust quota or input explicitly")
        started = self.clock()
        waited, backend_started = 0.0, False
        try:
            while True:
                now = self.clock()
                while self.history and now - self.history[0][0] >= 60:
                    self.history.popleft()
                if sum(tokens for _, tokens in self.history) + estimate <= self.max_tpm:
                    break
                self.sleep(max(0.05, 60 - (now - self.history[0][0]) + 0.05))
            waited = self.clock() - started
            backend_started = True
            result = dict(self.backend.complete(messages, max_new_tokens))
        except BaseException as error:
            detail = dict(getattr(error, "call_timing", {}))
            detail["breakdown_complete"] = detail.get("breakdown_complete", not backend_started)
            detail["rate_limit_wait_seconds"] = waited if backend_started else self.clock() - started
            error.call_timing = detail
            raise
        usage = result.get("usage", {})
        actual = usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)) or estimate
        self.history.append((self.clock(), actual))
        result["api_client_seconds_including_retries"] = result.get("seconds")
        result["rate_limit_wait_seconds"] = round(waited, 6)
        result["seconds"] = round(self.clock() - started, 6)
        detail = dict(result.get("timing", {}))
        detail["breakdown_complete"] = detail.get("breakdown_complete", False)
        detail["rate_limit_wait_seconds"] = waited
        result["timing"] = detail
        return result


def refine(safe, initial, critic, answerer, prompts, state, emit, ledger, max_revisions=3):
    """Shared SFT/PPO loop; references are never passed to either backend."""
    current = initial
    seen = {current}
    for revision in range(max_revisions + 1):
        rationale, answer, _ = parse_answer(current)
        messages = prompts.critic_messages(safe, {"rationale": rationale, "answer": answer})
        emit({"stage": "critique_request", "revision": revision, "messages": messages})
        result = call_model("critic", critic, messages, 384, ledger, emit, revision)
        label, feedback = parse_verdict(result["text"], result.get("finish_reason"))
        emit({"stage": "critique", "revision": revision, "response": result, "verdict": label})
        state["critique_count"] += 1
        if label == "Invalid":
            state.update(status="error", stop_reason="invalid_critic_output")
            return
        if label == "Good":
            state.update(accepted=True, stop_reason="good")
            return
        if revision == max_revisions:
            state["stop_reason"] = "max_revisions"
            return
        messages = prompts.answer_messages(safe, current, feedback)
        emit({"stage": "revision_request", "revision": revision + 1, "messages": messages})
        result = call_model("qwen", answerer, messages, 512, ledger, emit, revision + 1)
        revised = result["text"].strip()
        state["revision_count"] += 1
        emit({"stage": "revision", "revision": state["revision_count"], "response": result})
        if not revised:
            state.update(status="error", stop_reason="empty_revision")
            return
        # Preserve the most recent response even when repetition triggers stopping.
        current = revised
        state["final_response"] = current
        if current in seen:
            state["stop_reason"] = "repeated_answer"
            return
        seen.add(current)


def evaluate_item(row, initial_record, system, config_id, attempt, trace_path, *,
                  critic=None, answerer=None, prompts=None, max_revisions=3, clock=None):
    initial = initial_record["initial_response"]["raw_output"].strip()
    state = {"status": "success", "final_response": initial, "accepted": None if system == "baseline" else False,
             "revision_count": 0, "critique_count": 0, "stop_reason": "baseline"}
    ledger = TimingLedger(clock)
    started, interruption = ledger.clock(), None
    with TraceWriter(trace_path, str(row["sample_id"]), ledger, system != "baseline") as emit:
        emit({"stage": "initial_answer", "source": "shared_initial_cache", "text": initial,
              "inference_log": initial_record["inference_log"]})
        try:
            if system != "baseline":
                refine(public_input(row), initial, critic, answerer, prompts, state, emit, ledger, max_revisions)
        except KeyboardInterrupt as exc:
            interruption = exc
            emit({"stage": "interrupted", "revision_count": state["revision_count"],
                  "critique_count": state["critique_count"]})
        except Exception as exc:
            message = str(exc)
            key = os.environ.get("SILICONFLOW_API_KEY")
            if key:
                message = message.replace(key, "[REDACTED]")
            message = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", message)
            state.update(status="error", stop_reason="runtime_error",
                         error={"type": type(exc).__name__, "message": message})
            emit({"stage": "error", "error": state["error"]})
        # Answer extraction is part of processing; reference-based scoring is not.
        _, final_answer, final_parse = parse_answer(state["final_response"])
    raw_loop_seconds = ledger.clock() - started
    initial_seconds = initial_record["inference_log"]["latency_sec"]
    timing = ledger.finish(raw_loop_seconds, initial_seconds, system == "baseline")
    if interruption is not None:
        raise InterruptedEvaluation({"schema_version": SCHEMA_VERSION, "config_id": config_id,
            "question_id": str(row["sample_id"]), "system": system, "attempt": attempt,
            "status": "interrupted", "revision_count": state["revision_count"],
            "critique_count": state["critique_count"], "timing": timing, "trace_file": str(trace_path)})
    # References are accessed for scoring only after the model loop has ended.
    scoring_started = ledger.clock()
    _, initial_answer, initial_parse = parse_answer(initial)
    initial_scores, final_scores = score(initial_answer, row["answers"]), score(final_answer, row["answers"])
    timing["answer_scoring_seconds"] = ledger.clock() - scoring_started
    timing["evaluation_wall_seconds"] = ledger.clock() - started
    return {"schema_version": SCHEMA_VERSION, "config_id": config_id, "question_id": str(row["sample_id"]),
            "question": row["question"], "system": system, "attempt": attempt,
            **state, "initial_response": initial, "initial_answer": initial_answer, "final_answer": final_answer,
            "references": row["answers"], "scoring_standard": SCORING_STANDARD,
            "initial_accuracy": initial_scores["relaxed_accuracy"],
            "initial_exact_match": initial_scores["exact_match"],
            "final_answer_exact_match": final_scores["exact_match"],
            "final_answer_relaxed_match": final_scores["relaxed_accuracy"],
            "correct": state["status"] == "success" and final_scores["relaxed_accuracy"],
            "exact_match": state["status"] == "success" and final_scores["exact_match"],
            "legacy_accuracy": state["status"] == "success" and final_scores["legacy_accuracy"],
            "initial_parse_method": initial_parse, "final_parse_method": final_parse,
            "timing": timing,
            "trace_file": str(trace_path)}


def read_checkpoint(path, config_id, selected):
    """Recover only an incomplete final append; interior corruption is an error."""
    path = Path(path)
    if not path.exists():
        return {}, False
    completed, repaired = {}, False
    with path.open("rb+") as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if handle.read(1) or line.endswith(b"\n"):
                    raise ValueError("Corrupt checkpoint record; only an incomplete final line can be repaired")
                handle.truncate(start)
                handle.flush()
                os.fsync(handle.fileno())
                repaired = True
                break
            sid = row["question_id"]
            if row["config_id"] != config_id or sid not in selected:
                raise ValueError("Checkpoint configuration or question IDs differ")
            old = completed.get(sid)
            expected_attempt = old["attempt"] + 1 if old else 1
            if row["attempt"] != expected_attempt or (old and old["status"] != "error"):
                raise ValueError(f"Unexpected duplicate/attempt in checkpoint: {sid}")
            completed[sid] = row
        # A complete JSON object lacking a newline must not be joined to the next append.
        handle.seek(0, 2)
        if handle.tell():
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                handle.seek(0, 2)
                handle.write(b"\n")
    return completed, repaired


def summarize(records, selected, config_id, history=None, interruptions=None):
    rows = [records[sid] for sid in selected if sid in records]
    successful = [r for r in rows if r["status"] == "success"]
    mean = lambda values: statistics.mean(values) if values and all(v is not None for v in values) else None
    timed_successes = [r for r in successful if r["timing"]["qwen_breakdown_complete"]
                       and r["timing"]["timing_accounting_consistent"]]
    timing_ready = len(timed_successes) == len(selected)
    history = list(rows if history is None else history)
    interruptions = list(interruptions or [])
    all_attempts = history + interruptions
    correct = sum(r["correct"] for r in rows)
    return {"schema_version": SCHEMA_VERSION, "config_id": config_id,
            "system": rows[0]["system"] if rows else None,
            "scoring_standard": SCORING_STANDARD, "main_metric": MAIN_METRIC_DESCRIPTION,
            "timing_standard": TIMING_STANDARD,
            "n_planned": len(selected), "n_attempted": len(rows), "n_pending": len(selected) - len(rows),
            "n_success": len(successful), "n_error": len(rows) - len(successful),
            "n_correct": correct, "n_exact_match": sum(r["exact_match"] for r in rows),
            "accuracy": correct / len(rows) if rows else None,
            "accuracy_full_selection": correct / len(selected) if len(rows) == len(selected) else None,
            "accuracy_successful_only": correct / len(successful) if successful else None,
            "legacy_accuracy": mean([int(r["legacy_accuracy"]) for r in rows]),
            "exact_match": mean([int(r["exact_match"]) for r in rows]),
            "initial_accuracy": mean([int(r["initial_accuracy"]) for r in rows]),
            "initial_exact_match": mean([int(r["initial_exact_match"]) for r in rows]),
            "mean_revisions": mean([r["revision_count"] for r in rows]),
            "mean_cached_initial_api_seconds": mean([r["timing"]["cached_initial_api_seconds"] for r in rows]),
            "mean_postprocess_wall_seconds": mean([r["timing"]["postprocess_wall_seconds"] for r in rows]),
            "mean_postprocess_processing_seconds": mean([r["timing"]["postprocess_processing_seconds"] for r in rows]),
            "ready_for_complete_timing_comparison": timing_ready,
            "n_successful_timing_records": len(timed_successes),
            "mean_estimated_combined_seconds": mean([r["timing"]["estimated_combined_seconds"] for r in timed_successes]) if timing_ready else None,
            "mean_estimated_combined_seconds_successful_only": mean([r["timing"]["estimated_combined_seconds"] for r in timed_successes]),
            "mean_estimated_combined_wall_seconds": mean([r["timing"]["estimated_combined_wall_seconds"] for r in rows]),
            "mean_postprocess_seconds_successful_only": mean([r["timing"]["postprocess_wall_seconds"] for r in successful]),
            "mean_trace_io_seconds": mean([r["timing"]["trace_io_seconds"] for r in rows]),
            "mean_critic_call_seconds": mean([r["timing"]["critic_call_seconds"] for r in rows]),
            "mean_qwen_call_seconds": mean([r["timing"]["qwen_call_seconds"] for r in rows]),
            "mean_qwen_rate_limit_wait_seconds": mean([r["timing"]["qwen_rate_limit_wait_seconds"] for r in rows]),
            "mean_qwen_retry_wait_seconds": mean([r["timing"]["qwen_retry_wait_seconds"] for r in rows]),
            "mean_qwen_failed_request_seconds": mean([r["timing"]["qwen_failed_request_seconds"] for r in rows]),
            "mean_qwen_successful_request_seconds": mean([r["timing"]["qwen_successful_request_seconds"] for r in rows]),
            "qwen_http_attempt_count": sum(r["timing"]["qwen_http_attempt_count"] for r in rows),
            "qwen_retry_count": sum(r["timing"]["qwen_retry_count"] for r in rows),
            "n_finished_attempt_records": len(history), "n_interrupted_attempts": len(interruptions),
            "all_attempt_postprocess_wall_seconds": sum(r["timing"]["postprocess_wall_seconds"] for r in all_attempts),
            "all_attempt_trace_io_seconds": sum(r["timing"]["trace_io_seconds"] for r in all_attempts),
            "all_attempt_qwen_http_attempt_count": sum(r["timing"]["qwen_http_attempt_count"] for r in all_attempts),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
            "initial_parse_methods": dict(Counter(r["initial_parse_method"] for r in rows)),
            "final_parse_methods": dict(Counter(r["final_parse_method"] for r in rows)),
            "timing_note": "All combined times reuse historical initial successful API latency and are estimates, never contemporaneous end-to-end measurements. Postprocess excludes trace persistence. Processing also excludes observed local rate-limit waits, retry backoff and failed Qwen requests; successful API time still includes network/provider queueing. Historical initial waits/retries are unknown. Full-selection primary timing is unavailable if pending/error/incomplete timing records remain. Failed, retried and interrupted effort is reported separately."}


def export_results(output, completed, selected, config_id):
    history_path, interruptions_path = output / "results.jsonl", output / "interrupted_attempts.jsonl"
    history = list(read_jsonl(history_path)) if history_path.exists() else None
    interruptions = list(read_jsonl(interruptions_path)) if interruptions_path.exists() else None
    summary = summarize(completed, selected, config_id, history, interruptions)
    write_json(output / "summary.json", summary)
    columns = ["question_id", "system", "status", "references", "initial_answer", "final_answer", "initial_accuracy", "initial_exact_match",
               "final_answer_relaxed_match", "final_answer_exact_match", "correct", "exact_match", "legacy_accuracy", "revision_count", "critique_count",
               "accepted", "stop_reason", "cached_initial_api_seconds", "postprocess_wall_seconds",
               "postprocess_processing_seconds", "trace_io_seconds", "critic_call_seconds", "qwen_call_seconds",
               "qwen_rate_limit_wait_seconds", "qwen_retry_wait_seconds", "qwen_failed_request_seconds",
               "qwen_successful_request_seconds", "qwen_http_attempt_count", "qwen_retry_count",
               "estimated_combined_seconds", "estimated_combined_wall_seconds", "timing_standard",
               "qwen_breakdown_complete", "timing_accounting_consistent", "attempt", "scoring_standard", "config_id", "trace_file"]
    temporary = output / "results.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for sid in selected:
            if sid in completed:
                row = completed[sid]
                flat = {**row, **row["timing"], "references": json.dumps(row["references"], ensure_ascii=False)}
                writer.writerow({k: flat.get(k) for k in columns})
    temporary.replace(output / "results.csv")
    # 一行基础汇总，供任务三人员二直接合并三套系统的结果表。
    summary_columns = ["system", "scoring_standard", "n_planned", "n_attempted", "n_pending", "n_success", "n_error",
                       "n_correct", "accuracy", "exact_match", "initial_accuracy", "mean_revisions",
                       "mean_cached_initial_api_seconds", "mean_postprocess_wall_seconds",
                       "mean_postprocess_processing_seconds", "mean_estimated_combined_seconds",
                       "mean_estimated_combined_wall_seconds", "mean_trace_io_seconds",
                       "mean_qwen_rate_limit_wait_seconds", "mean_qwen_retry_wait_seconds",
                       "mean_qwen_failed_request_seconds", "ready_for_complete_timing_comparison",
                       "n_interrupted_attempts", "all_attempt_postprocess_wall_seconds", "timing_standard", "config_id"]
    available = [completed[sid] for sid in selected if sid in completed]
    flat_summary = {**summary, "system": available[0]["system"] if available else None}
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerow({k: flat_summary.get(k) for k in summary_columns})
    temporary.replace(output / "summary.csv")


def model_metadata(args, rows):
    if args.system == "baseline":
        return None
    if not args.base_model:
        raise ValueError("SFT/PPO needs --base-model pointing to a local Llama-3.1-8B-Instruct directory")
    base, adapter = args.base_model.resolve(), args.adapter.resolve()
    config_path = base / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing local base config: {config_path}; no model is downloaded automatically")
    config = json.loads(config_path.read_text())
    architecture = tuple(config.get(k) for k in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size"))
    if architecture != ("llama", 4096, 32, 128256):
        raise ValueError("Base architecture must match Llama-3.1-8B")
    if not all((base / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        raise ValueError("Base tokenizer.json and tokenizer_config.json are required")
    adapter_config = adapter / "adapter_config.json"
    if not adapter_config.is_file() or not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError(f"Missing LoRA configuration/weights in {adapter}")
    ac = json.loads(adapter_config.read_text())
    if ac.get("peft_type") != "LORA" or ac.get("task_type") != "CAUSAL_LM":
        raise ValueError("This backend expects a causal-LM LoRA adapter")
    manifest_path = args.training_manifest or adapter / "training_complete.json"
    if not manifest_path.is_file():
        raise ValueError("A normalized training manifest is required; see README PPO handoff format")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed" or manifest.get("steps", 0) < 1:
        raise ValueError("Training manifest does not indicate completed optimization")
    if not isinstance(manifest.get("source_ids"), dict) or not all(
            isinstance(manifest["source_ids"].get(s), list) for s in ("train", "val")):
        raise ValueError("Training manifest must list source_ids.train and source_ids.val")
    trained_ids = {str(sid) for values in manifest["source_ids"].values() for sid in values}
    if trained_ids & set(rows):
        raise ValueError("Held-out evaluation IDs overlap training/validation IDs")
    training_base = str(manifest.get("base_model", ac.get("base_model_name_or_path", "")))
    if "llama-3.1-8b-instruct" not in training_base.lower():
        raise ValueError("Training provenance must identify Llama-3.1-8B-Instruct")
    base_files = {}
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "model.safetensors.index.json"):
        path = base / name
        if path.is_file():
            base_files[name] = digest(path)
    index = base / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(not (base / name).is_file() for name in names):
        raise ValueError("Base safetensors weights are incomplete")
    # Hash once before loading; directory names alone cannot identify model weights.
    weights = {name: digest(base / name) for name in sorted(names)}
    return {"base_directory": str(base), "base_expected_repository": "meta-llama/Llama-3.1-8B-Instruct",
            "base_files_sha256": base_files, "base_weights_sha256": weights,
            "base_origin_note": "Architecture is checked; compare weight hashes with the training owner's base to verify exact origin.",
            "adapter_directory": str(adapter), "adapter_weights_sha256": digest(adapter / "adapter_model.safetensors"),
            "adapter_config_sha256": digest(adapter_config), "training_manifest_sha256": digest(manifest_path),
            "training_steps": manifest["steps"], "training_recorded_base": training_base,
            "precision": "full_precision" if args.full_precision else "nf4"}


def get_backends(args):
    from qwen_client import QwenAPI
    sys.path.insert(0, str(args.critic_project.resolve()))
    models = importlib.import_module("criticlab.models")
    prompts = importlib.import_module("criticlab.prompts")
    # The handoff checks old/new absolute paths for equality. Validate architecture,
    # manifests and hashes above instead; never rewrite the original training record.
    critic = models.LlamaCritic(str(args.base_model.resolve()), args.adapter.resolve(),
                               require_trained=False, quantized=not args.full_precision)
    answerer = RateLimitedAnswerer(QwenAPI(model=args.answer_model, base_url=args.api_base_url), args.max_tpm)
    return critic, answerer, prompts


def warmup_critic(critic, prompts, row, initial_record, calls, clock=time.perf_counter):
    """Warm only the local critic, without gold references or Qwen API requests."""
    started = clock()
    rationale, answer, _ = parse_answer(initial_record["initial_response"]["raw_output"])
    messages = prompts.critic_messages(public_input(row), {"rationale": rationale, "answer": answer})
    for _ in range(calls):
        critic.complete(messages, 384)
    return clock() - started


def append_durable(path, record):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", choices=["baseline", "sft", "ppo"], required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_SOURCE / "eval_2691.jsonl")
    p.add_argument("--initial-log", type=Path, default=DEFAULT_SOURCE / "qwen_initial_2691.jsonl")
    p.add_argument("--critic-project", type=Path, default=DEFAULT_CRITIC)
    p.add_argument("--base-model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--training-manifest", type=Path)
    p.add_argument("--full-precision", action="store_true")
    p.add_argument("--answer-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--api-base-url", default="https://api.siliconflow.cn/v1")
    p.add_argument("--max-tpm", type=int, default=45000, help="Conservative serial Qwen token budget per 60 seconds")
    p.add_argument("--max-revisions", type=int, choices=range(4), default=3)
    p.add_argument("--warmup-calls", type=int, default=1, help="Local critic warmup calls outside per-item timing; no Qwen calls")
    p.add_argument("--limit", type=int, default=0, help="0 = all; positive = seeded sample")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--ids-file", type=Path, help="JSON list or one ID per line; can reuse selected_ids.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--check-only", action="store_true", help="Validate without importing torch or invoking models")
    p.add_argument("--retry-errors", action="store_true", help="Append a new attempt for failed items only")
    return p


def main(argv=None):
    invocation_started = time.perf_counter()
    invocation_utc = datetime.now(timezone.utc).isoformat()
    args = parser().parse_args(argv)
    if args.system == "sft" and args.adapter is None:
        args.adapter = args.critic_project / "adapter_full"
    if args.system == "ppo" and args.adapter is None:
        raise ValueError("PPO is pending task-two delivery: specify --adapter and its training manifest")
    # 步骤 1：读取题目/标准答案和已有 Qwen 原始回答，严格核对一一对应关系。
    print("[1/8] 读取评测数据和已有回答，核对 ID、问题与文档。", flush=True)
    rows, logs = load_inputs(args.data, args.initial_log)
    # 步骤 2：确定共同的测试题目及顺序。
    selected = select_ids(rows, args.limit, args.seed, args.ids_file)
    print(f"[2/8] 固定本次评测题目：{len(selected)} 条。", flush=True)
    models = {r["inference_log"]["model_name"] for r in logs.values()}
    systems = {r["prompt"]["system_prompt"] for r in logs.values()}
    if models != {args.answer_model} or len(systems) != 1:
        raise ValueError("Initial cache contains different model identities or system prompts")
    if args.max_tpm <= 0:
        raise ValueError("max-tpm must be positive")
    if args.warmup_calls < 0:
        raise ValueError("warmup-calls must be nonnegative")
    # 步骤 3：核对模型与训练信息；baseline 不需要本地模型。
    metadata = model_metadata(args, rows)
    print(f"[3/8] 核对模型与配置，统一评分标准：{SCORING_STANDARD}。", flush=True)
    common = {"schema_version": SCHEMA_VERSION, "data_sha256": digest(args.data),
              "initial_log_sha256": digest(args.initial_log), "selected_ids": selected,
              "answer_parser": "task1_last_Final_Answer_else_last_line_v1",
              "main_metric": SCORING_STANDARD, "auxiliary_metric": "normalized_exact_match_v1",
              "answer_model": args.answer_model,
              "max_revisions": args.max_revisions, "revision_max_tokens": 512, "critic_max_tokens": 384,
              "temperature": 0, "cached_initial_answers": True,
              "timing_standard": TIMING_STANDARD,
              "warmup_calls": args.warmup_calls if args.system != "baseline" else 0,
              "engine_sha256": digest(__file__),
              "support_code_sha256": {name: digest(Path(__file__).with_name(name))
                                      for name in ("timing.py", "qwen_client.py")}}
    upstream = {}
    if args.system != "baseline":
        for name in ("criticlab/models.py", "criticlab/prompts.py"):
            upstream[name] = digest(args.critic_project / name)
    common["upstream_code_sha256"] = upstream
    config = {"protocol": common, "system": args.system, "model": metadata,
              "api_base_url": args.api_base_url if args.system != "baseline" else None,
              "max_tpm": args.max_tpm if args.system != "baseline" else None}
    config_id = identity(config)
    print(json.dumps({"system": args.system, "selected": len(selected), "config_id": config_id,
                      "mode": "check_only" if args.check_only else "evaluate"}, ensure_ascii=False), flush=True)
    if args.check_only:
        return 0
    if args.system != "baseline" and not os.environ.get("SILICONFLOW_API_KEY"):
        raise ValueError("Set SILICONFLOW_API_KEY in the environment for Qwen revisions")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Do not allow concurrent appenders into one experiment directory.
    import fcntl
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another evaluator is using this output directory") from None
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if old["config_id"] != config_id:
                raise ValueError("Output belongs to another configuration; choose a new --output directory")
        else:
            if any(output.iterdir()) and any(p.name != ".lock" for p in output.iterdir()):
                raise ValueError("Output directory has files but no experiment manifest")
            write_json(manifest_path, {"config_id": config_id, "config": config,
                "data_path": str(args.data.resolve()), "initial_log_path": str(args.initial_log.resolve()),
                "created_at": datetime.now(timezone.utc).isoformat()})
            write_json(output / "selected_ids.json", selected)
        # 步骤 4：创建结果目录或恢复相同配置的断点。
        completed, repaired = read_checkpoint(output / "results.jsonl", config_id, set(selected))
        if repaired:
            print("Recovered an incomplete final checkpoint append", flush=True)
        pending = [sid for sid in selected if sid not in completed or (
            args.retry_errors and completed[sid]["status"] == "error")]
        print(f"[4/8] 恢复已有结果，本次待处理 {len(pending)} 条。", flush=True)
        critic = answerer = prompts = None
        loading_seconds = warmup_seconds = 0.0
        # 步骤 5：按需加载批判模型和 Qwen 修正客户端。
        if pending and args.system != "baseline":
            loading_started = time.perf_counter()
            critic, answerer, prompts = get_backends(args)
            loading_seconds = time.perf_counter() - loading_started
            if args.warmup_calls:
                sid = pending[0]
                warmup_seconds = warmup_critic(critic, prompts, rows[sid], logs[sid], args.warmup_calls)
        print("[5/8] 运行接口就绪；baseline 直接使用缓存回答。", flush=True)
        traces = output / "traces"
        traces.mkdir(exist_ok=True)
        runtime = {"started_at": invocation_utc, "config_id": config_id, "system": args.system,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "hostname": platform.node(), "model_loading_seconds": loading_seconds,
                   "critic_warmup_seconds": warmup_seconds,
                   "critic_warmup_calls": args.warmup_calls if pending and critic is not None else 0,
                   "setup_seconds_including_loading_and_warmup": time.perf_counter() - invocation_started,
                   "note": "Invocation wall time includes setup, warmup, scoring, I/O and exports; excludes cached historical initial generation. Setup components overlap and must not be summed."}
        if critic is not None:
            import torch
            runtime["cuda_device_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            runtime["torch_version"] = torch.__version__
        runtime_path = output / f"runtime_{time.time_ns()}.json"
        write_json(runtime_path, {**runtime, "status": "running"})
        run_status = "interrupted_or_failed"
        try:
            # 步骤 6-7：得到最终回答后，evaluate_item 统一解析并评分；随后逐题保存。
            print("[6-7/8] 逐题运行、提取最终答案、宽松评分，并保存次数、耗时和轨迹。", flush=True)
            with (output / "results.jsonl").open("a", encoding="utf-8") as handle:
                for index, sid in enumerate(pending, 1):
                    attempt = completed[sid]["attempt"] + 1 if sid in completed else 1
                    token = hashlib.sha256(sid.encode()).hexdigest()
                    trace_path = traces / f"{token}.attempt{attempt}.jsonl"
                    # An interrupted attempt may have a trace but no final record; retain it.
                    if trace_path.exists():
                        trace_path = traces / f"{token}.attempt{attempt}.{time.time_ns()}.jsonl"
                    try:
                        result = evaluate_item(rows[sid], logs[sid], args.system, config_id, attempt, trace_path,
                            critic=critic, answerer=answerer, prompts=prompts, max_revisions=args.max_revisions)
                    except InterruptedEvaluation as exc:
                        append_durable(output / "interrupted_attempts.jsonl", exc.record)
                        raise
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                    # Cached baseline evaluation is cheap to replay. Avoid thousands
                    # of synchronous disk barriers on shared network filesystems.
                    if args.system != "baseline" or index % 100 == 0 or index == len(pending):
                        os.fsync(handle.fileno())
                    completed[sid] = result
                    if index % 100 == 0 or index == len(pending):
                        export_results(output, completed, selected, config_id)
                        print(f"Saved {len(completed)}/{len(selected)}; latest={sid} status={result['status']}", flush=True)
            run_status = "finished"
        finally:
            export_results(output, completed, selected, config_id)
            write_json(runtime_path, {**runtime, "status": run_status,
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "invocation_wall_seconds": time.perf_counter() - invocation_started})
        summary = json.loads((output / "summary.json").read_text())
        # 步骤 8：导出逐题表、基础汇总表和实验清单。
        print(f"[8/8] 已输出 results.csv、summary.csv、summary.json：{output}", flush=True)
        print(json.dumps({k: summary[k] for k in ("n_planned", "n_attempted", "n_error", "n_correct", "accuracy", "exact_match", "mean_revisions")}, indent=2))
        return 0 if summary["n_pending"] == summary["n_error"] == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; completed records and partial traces are preserved for resume.", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"Evaluation setup error: {error}", file=sys.stderr)
        raise SystemExit(2)
