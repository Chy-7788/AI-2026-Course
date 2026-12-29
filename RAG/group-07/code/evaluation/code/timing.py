"""Non-overlapping timing accounting; all durations use a monotonic clock."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


TIMING_STANDARD = "cached_stages_trace_io_excluded_v2"


class InterruptedEvaluation(KeyboardInterrupt):
    def __init__(self, record):
        super().__init__("Evaluation interrupted")
        self.record = record


class TimingLedger:
    def __init__(self, clock=None):
        self.clock = clock or time.perf_counter
        self.trace_io_seconds = 0.0
        self.critic_call_seconds = 0.0
        self.critic_generation_seconds = 0.0
        self.qwen_call_seconds = 0.0
        self.qwen_rate_limit_wait_seconds = 0.0
        self.qwen_retry_wait_seconds = 0.0
        self.qwen_failed_request_seconds = 0.0
        self.qwen_successful_request_seconds = 0.0
        self.qwen_http_attempt_count = 0
        self.qwen_retry_count = 0
        self.qwen_breakdown_complete = True

    def record_call(self, kind, seconds, result=None, error=None):
        if kind == "critic":
            self.critic_call_seconds += seconds
            if result and isinstance(result.get("seconds"), (int, float)):
                self.critic_generation_seconds += result["seconds"]
            return
        self.qwen_call_seconds += seconds
        detail = (result or {}).get("timing") or getattr(error, "call_timing", None)
        if not detail:
            self.qwen_breakdown_complete = False
            return
        self.qwen_breakdown_complete &= detail.get("breakdown_complete", False)
        for field in ("rate_limit_wait_seconds", "retry_wait_seconds", "failed_request_seconds",
                      "successful_request_seconds", "http_attempt_count", "retry_count"):
            name = "qwen_" + field
            setattr(self, name, getattr(self, name) + detail.get(field, 0))

    def finish(self, raw_loop_seconds, initial_seconds, baseline=False):
        # Trace persistence is kept for durability, but must not inflate inference latency.
        post_wall = 0.0 if baseline else max(0.0, raw_loop_seconds - self.trace_io_seconds)
        waits = self.qwen_rate_limit_wait_seconds + self.qwen_retry_wait_seconds
        unsuccessful = self.qwen_failed_request_seconds
        processing = max(0.0, post_wall - waits - unsuccessful)
        calls = self.critic_call_seconds + self.qwen_call_seconds
        overhead = max(0.0, post_wall - calls)
        consistent = (calls <= post_wall + 1e-5 and
                      waits + unsuccessful + self.qwen_successful_request_seconds <= self.qwen_call_seconds + 1e-5)
        result = {"timing_standard": TIMING_STANDARD,
                  "cached_initial_api_seconds": initial_seconds,
                  "postprocess_wall_seconds": post_wall,
                  "postprocess_processing_seconds": processing,
                  "trace_io_seconds": self.trace_io_seconds,
                  "critic_call_seconds": self.critic_call_seconds,
                  "critic_generation_seconds": self.critic_generation_seconds,
                  "qwen_call_seconds": self.qwen_call_seconds,
                  "qwen_rate_limit_wait_seconds": self.qwen_rate_limit_wait_seconds,
                  "qwen_retry_wait_seconds": self.qwen_retry_wait_seconds,
                  "qwen_failed_request_seconds": self.qwen_failed_request_seconds,
                  "qwen_successful_request_seconds": self.qwen_successful_request_seconds,
                  "qwen_http_attempt_count": self.qwen_http_attempt_count,
                  "qwen_retry_count": self.qwen_retry_count,
                  "prompt_and_control_seconds": overhead,
                  # The primary combined estimate excludes observable rate/retry/failure overhead
                  # to better match the historical successful initial-request measurement.
                  "estimated_combined_seconds": initial_seconds + processing if self.qwen_breakdown_complete and consistent else None,
                  "estimated_combined_wall_seconds": initial_seconds + post_wall,
                  "current_loop_wall_seconds_including_trace_io": raw_loop_seconds,
                  "qwen_breakdown_complete": self.qwen_breakdown_complete,
                  "timing_accounting_consistent": consistent,
                  "combined_is_contemporaneous_measurement": False,
                  "historical_initial_wait_retry_times_available": False}
        return {k: round(v, 9) if isinstance(v, float) else v for k, v in result.items()}


class TraceWriter:
    def __init__(self, path, sid, ledger, durable):
        self.path, self.sid, self.ledger, self.durable = Path(path), sid, ledger, durable
        self.handle = None

    def __enter__(self):
        started = self.ledger.clock()
        try:
            self.handle = self.path.open("x", encoding="utf-8")
        finally:
            self.ledger.trace_io_seconds += self.ledger.clock() - started
        return self.emit

    def emit(self, event):
        started = self.ledger.clock()
        try:
            self.handle.write(json.dumps({"question_id": self.sid, **event}, ensure_ascii=False) + "\n")
            self.handle.flush()
            if self.durable:
                os.fsync(self.handle.fileno())
        finally:
            self.ledger.trace_io_seconds += self.ledger.clock() - started

    def __exit__(self, *exc):
        started = self.ledger.clock()
        try:
            self.handle.close()
        finally:
            self.ledger.trace_io_seconds += self.ledger.clock() - started


def call_model(kind, backend, messages, max_tokens, ledger, emit, revision):
    started = ledger.clock()
    result, error = None, None
    try:
        result = backend.complete(messages, max_tokens)
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        seconds = ledger.clock() - started
        ledger.record_call(kind, seconds, result, error)
        emit({"stage": "model_call_timing", "kind": kind, "revision": revision,
              "call_wall_seconds": seconds, "completed": result is not None,
              "detail": (result or {}).get("timing") or getattr(error, "call_timing", None)})
