"""Qwen client with separate successful requests, failed attempts and backoff timing."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class TimedQwenError(RuntimeError):
    def __init__(self, message, timing):
        super().__init__(message)
        self.call_timing = timing


class QwenAPI:
    def __init__(self, model="Qwen/Qwen2.5-7B-Instruct", base_url="https://api.siliconflow.cn/v1",
                 *, api_key=None, max_attempts=4, timeout=120, clock=None, sleep=None, transport=None):
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self.key = api_key if api_key is not None else os.environ.get("SILICONFLOW_API_KEY", "")
        if not self.key:
            raise ValueError("Set SILICONFLOW_API_KEY in the process environment")
        self.max_attempts, self.timeout = max_attempts, timeout
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.clock, self.sleep = clock or time.perf_counter, sleep or time.sleep
        self.transport = transport or self._request

    def _request(self, payload):
        request = urllib.request.Request(self.url, data=payload, headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def complete(self, messages, max_new_tokens=512):
        started = self.clock()
        timing = {"successful_request_seconds": 0.0, "failed_request_seconds": 0.0,
                  "retry_wait_seconds": 0.0, "http_attempt_count": 0, "retry_count": 0,
                  "breakdown_complete": True}
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": 0,
                              "max_tokens": max_new_tokens, "stream": False}).encode()
        for attempt in range(self.max_attempts):
            timing["http_attempt_count"] += 1
            timing["retry_count"] = attempt
            request_started = self.clock()
            try:
                data = self.transport(payload)
                choice = data["choices"][0]
                text = choice["message"].get("content", "").strip()
                if not text:
                    raise ValueError("Qwen returned empty content")
            except BaseException as error:
                timing["failed_request_seconds"] += self.clock() - request_started
                if not isinstance(error, Exception):
                    error.call_timing = dict(timing)
                    raise
                retryable = (isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))
                             and not isinstance(error, urllib.error.HTTPError))
                if isinstance(error, urllib.error.HTTPError):
                    retryable = error.code in (429, 500, 502, 503, 504)
                    message = f"Qwen HTTP {error.code}; check model, credentials and quota"
                    error.close()
                else:
                    message = "Qwen request failed: " + type(error).__name__
                if not retryable or attempt + 1 == self.max_attempts:
                    raise TimedQwenError(message, dict(timing)) from None
                wait_started = self.clock()
                try:
                    self.sleep(min(2 ** (attempt + 2), 30))
                except BaseException as interruption:
                    timing["retry_wait_seconds"] += self.clock() - wait_started
                    interruption.call_timing = dict(timing)
                    raise
                timing["retry_wait_seconds"] += self.clock() - wait_started
                continue
            timing["successful_request_seconds"] += self.clock() - request_started
            return {"text": text, "model": self.model, "usage": data.get("usage", {}),
                    "seconds": self.clock() - started, "finish_reason": choice.get("finish_reason"),
                    "timing": dict(timing)}
        raise AssertionError("max_attempts must be positive")
