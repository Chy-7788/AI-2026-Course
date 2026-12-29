"""Qwen generation through SiliconFlow only; no Critic or local model loading."""
from __future__ import annotations

from datetime import datetime, timezone
from collections import deque
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import tempfile
import threading
import time

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI

from frozen_protocol import BASE_URL, INITIAL_SETTINGS, MODEL, REVISION_SETTINGS, initial_messages, parse_answer, revision_messages


class QwenRequestError(RuntimeError):
    def __init__(self, message, timing):
        super().__init__(message)
        self.call_timing = dict(timing)


class QwenCacheError(RuntimeError):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _timing():
    return {"successful_request_seconds": 0.0, "failed_request_seconds": 0.0,
            "retry_wait_seconds": 0.0, "rate_limit_wait_seconds": 0.0, "http_attempt_count": 0, "retry_count": 0,
            "breakdown_complete": True}


class RequestLimiter:
    """Reserve a conservative token bound, then settle against reported usage."""

    def __init__(self, rpm, tpm):
        if type(rpm) is not int or type(tpm) is not int or min(rpm, tpm) < 1:
            raise ValueError("RPM and TPM limits must be positive integers")
        self.rpm, self.tpm = rpm, tpm
        self.entries, self.lock = deque(), threading.Lock()

    def acquire(self, tokens):
        if tokens > self.tpm:
            raise ValueError("Conservative request reservation exceeds the configured TPM budget")
        while True:
            with self.lock:
                now = time.monotonic()
                while self.entries and now - self.entries[0][0] >= 60:
                    self.entries.popleft()
                if len(self.entries) < self.rpm and sum(entry[1] for entry in self.entries) + tokens <= self.tpm:
                    ticket = [now, tokens]
                    self.entries.append(ticket)
                    return ticket
                delay = max(0.01, 60 - (now - self.entries[0][0]))
            time.sleep(delay)

    def settle(self, ticket, usage):
        if usage is not None and type(usage.get("total_tokens")) is int:
            with self.lock:
                ticket[1] = usage["total_tokens"]


class QwenGeneratorClient:
    """Only SILICONFLOW_API_KEY supplies credentials; cache hits make no request.

    The result keeps the old QwenAPI text/model/usage/seconds/finish_reason/timing
    fields. On cache hits, usage is historical and request_usage is zero; seconds
    and timing describe this call, with original time in cached_request_seconds.
    """

    def __init__(self, cache_dir=None, *, timeout=120, max_attempts=4, requests_per_minute=30, tokens_per_minute=45000, run_id=None):
        key = os.getenv("SILICONFLOW_API_KEY", "")
        if not key.strip():
            raise ValueError("SILICONFLOW_API_KEY is absent from the process environment")
        if not isinstance(timeout, (int, float)) or timeout <= 0 or type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("timeout and max_attempts must be positive")
        self._secret = key
        self.timeout, self.max_attempts = timeout, max_attempts
        self.run_id = run_id
        self.limiter = RequestLimiter(requests_per_minute, tokens_per_minute)
        self._event_lock, self._locks_guard = threading.Lock(), threading.Lock()
        self._question_locks = {}
        self.cache_dir = Path(cache_dir or Path(__file__).resolve().parent / "qwen_cache").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # SDK debug logging must not expose request headers or exception bodies.
        for name in ("openai", "httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.CRITICAL + 1)
        for name, logger in logging.Logger.manager.loggerDict.items():
            if isinstance(logger, logging.Logger) and name.startswith(("openai.", "httpx.", "httpcore.")):
                logger.disabled = True
        self._sdk = OpenAI(
            api_key=key, base_url=BASE_URL, max_retries=0, timeout=timeout,
            http_client=httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False),
        )

    def close(self):
        self._sdk.close()

    def _safe_json(self, value):
        data = _json(value)
        if self._secret in data:
            raise QwenRequestError("Credential-like data was blocked before persistence or generation", _timing())
        return data

    def _event(self, value):
        value = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id, **value}
        line = self._safe_json(value)
        with self._event_lock, (self.cache_dir / "request_events.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _save(self, path, value):
        data = self._safe_json(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=".pending-", delete=False) as handle:
                pending = Path(handle.name)
                handle.write(data + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(pending, path)
        finally:
            if pending is not None and pending.exists():
                pending.unlink()

    def _complete(self, question_id, stage, revision, messages, settings, document_ids, submission_id):
        with self._locks_guard:
            lock = self._question_locks.setdefault((submission_id, question_id), threading.Lock())
        with lock:
            return self._complete_locked(question_id, stage, revision, messages, settings, document_ids, submission_id)

    def _complete_locked(self, question_id, stage, revision, messages, settings, document_ids, submission_id):
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("question_id must be a nonempty string")
        started = time.perf_counter()
        payload = {"model": MODEL, "messages": messages, **settings}
        if not isinstance(submission_id, str) or not submission_id:
            raise ValueError("submission_id must be a nonempty string")
        hashes = {"prompt_sha256": hashlib.sha256(_json(messages).encode("utf-8")).hexdigest(),
                  "retrieved_document_ids_sha256": hashlib.sha256(_json(document_ids).encode("utf-8")).hexdigest(),
                  "decoding_sha256": hashlib.sha256(_json(settings).encode("utf-8")).hexdigest()}
        identity = {"schema_version": 2, "submission_id": submission_id, "question_id": question_id,
                    "model_id": MODEL, **hashes, "stage": stage, "revision": revision,
                    "base_url": BASE_URL, "payload": payload}
        fingerprint = hashlib.sha256(self._safe_json(identity).encode("utf-8")).hexdigest()
        question_key = hashlib.sha256(question_id.encode("utf-8")).hexdigest()
        path = self.cache_dir / question_key / (fingerprint + ".json")
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                result = cached["response"]
                self._safe_json(cached)
                valid = (cached["request"] == identity and cached["request_sha256"] == fingerprint
                         and cached["response_sha256"] == hashlib.sha256(_json(result).encode("utf-8")).hexdigest()
                         and result["answer"] == parse_answer(result["text"])[1])
                if not valid:
                    raise ValueError("Cache fingerprint mismatch")
            except (OSError, ValueError, KeyError, TypeError):
                raise QwenCacheError("Question cache is invalid; preserved unchanged for review") from None
            current = {**result, "cache_hit": True, "cached_request_seconds": result["seconds"], "cached_timing": result["timing"],
                       "seconds": time.perf_counter() - started, "timing": _timing(),
                       "request_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            self._event({"question_id": question_id, "stage": stage, "revision": revision,
                         "request_sha256": fingerprint, "status": "cache_hit", "request_usage": current["request_usage"]})
            return current

        # shortcut: threads are coordinated here; the runner holds one process lease.
        timing = _timing()
        for attempt in range(self.max_attempts):
            wait_started = time.perf_counter()
            reservation = 256 + settings["max_tokens"] + sum(len(item["content"].encode("utf-8")) for item in messages)
            ticket = self.limiter.acquire(reservation)
            timing["rate_limit_wait_seconds"] += time.perf_counter() - wait_started
            timing["http_attempt_count"] += 1
            timing["retry_count"] = attempt
            request_started = time.perf_counter()
            usage = None
            try:
                response = self._sdk.chat.completions.create(**payload)
                usage = response.usage.model_dump(exclude_none=True) if response.usage is not None else None
                self.limiter.settle(ticket, usage)
                if response.model != MODEL:
                    raise ValueError("Returned model ID differs from the configured model")
                if not response.choices:
                    raise ValueError("No completion choice")
                choice = response.choices[0]
                text = (choice.message.content or "").strip()
                if not text:
                    raise ValueError("Empty completion")
                self._safe_json({"text": text, "usage": usage})
            except Exception as error:
                timing["failed_request_seconds"] += time.perf_counter() - request_started
                status = error.status_code if isinstance(error, APIStatusError) else None
                retryable = isinstance(error, APIConnectionError) or status in {429, 500, 502, 503, 504}
                self._event({"question_id": question_id, "stage": stage, "revision": revision,
                             "request_sha256": fingerprint, "status": "failed_attempt", "attempt": attempt + 1,
                             "http_status": status, "error_type": type(error).__name__, "usage": usage})
                if not retryable or attempt + 1 == self.max_attempts:
                    label = f"HTTP {status}" if status is not None else type(error).__name__
                    raise QwenRequestError(f"Qwen request failed ({label}); response body and credentials omitted", timing) from None
                base_delay = min(2 ** (attempt + 2), 30)
                delay = min(30, base_delay + random.uniform(0, min(1, base_delay / 4)))
                self._event({"question_id": question_id, "stage": stage, "revision": revision,
                             "request_sha256": fingerprint, "status": "retry_wait", "wait_seconds": delay})
                wait_started = time.perf_counter()
                time.sleep(delay)
                timing["retry_wait_seconds"] += time.perf_counter() - wait_started
                continue

            timing["successful_request_seconds"] += time.perf_counter() - request_started
            rationale, answer, method = parse_answer(text)
            result = {"submission_id": submission_id, "question_id": question_id, "stage": stage, "revision": revision,
                      "text": text, "rationale": rationale, "answer": answer, "parse_method": method,
                      "model": MODEL, "response_model": response.model, "usage": usage, "request_usage": usage,
                      "request_sha256": fingerprint, "fingerprints": hashes,
                      "created_at_utc": datetime.now(timezone.utc).isoformat(),
                      "origin_run_id": self.run_id,
                      "seconds": time.perf_counter() - started, "finish_reason": choice.finish_reason,
                      "timing": dict(timing), "cache_hit": False}
            self._save(path, {"request": identity, "request_sha256": fingerprint,
                              "response_sha256": hashlib.sha256(_json(result).encode("utf-8")).hexdigest(),
                              "response": result})
            self._event({"question_id": question_id, "stage": stage, "revision": revision,
                         "request_sha256": fingerprint, "status": "success", "usage": usage,
                         "timing": timing, "seconds": result["seconds"]})
            return result
        raise AssertionError("Positive max_attempts must return or raise")

    def generate_initial(self, example, *, submission_id=None):
        return self._complete(example["question_id"], "initial", 0, initial_messages(example), INITIAL_SETTINGS,
                              [doc["doc_id"] for doc in example["ctxs"]], submission_id or example["question_id"])

    def revise_answer(self, example, previous_response, feedback, *, revision):
        if type(revision) is not int or not 1 <= revision <= 3:
            raise ValueError("Revision index must be 1, 2 or 3; Critic stopping logic remains external")
        messages = revision_messages(example, previous_response, feedback)
        return self._complete(example["question_id"], "revision", revision, messages, REVISION_SETTINGS,
                              [doc["doc_id"] for doc in example["ctxs"]], example["question_id"])
