"""Offline SDK transport tests using temporary fixtures."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import secrets
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from openai import OpenAI as RealOpenAI

import frozen_protocol as frozen
from qwen_generator_client import QwenCacheError, QwenGeneratorClient, QwenRequestError


def completion(text="Final Answer: London."):
    return {"id": "offline-fixture", "object": "chat.completion", "created": 0, "model": frozen.MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 6, "total_tokens": 23}}


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.secret = secrets.token_urlsafe(32)
        self.environment = patch.dict(os.environ, {"SILICONFLOW_API_KEY": self.secret})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.temp = tempfile.TemporaryDirectory(prefix=".qwen-offline-test-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.example = {"question_id": "offline-test-only", "question": "Fixture question",
                        "ctxs": [{"rank": rank, "doc_id": str(rank), "title": "Fixture title", "text": "Fixture evidence"} for rank in range(1, 11)],
                        "answers": ["MUST_NOT_ENTER_PROMPT"], "gold_rationale": "MUST_NOT_ENTER_PROMPT"}

    def client(self, handler):
        real_client = lambda **kwargs: RealOpenAI(**{**kwargs, "http_client": httpx.Client(transport=httpx.MockTransport(handler))})
        with patch("qwen_generator_client.OpenAI", side_effect=real_client):
            client = QwenGeneratorClient(self.path)
        self.addCleanup(client.close)
        return client

    def test_frozen_initial_prompt_equals_real_cached_prompt(self):
        with ZipFile(frozen.FORMAL) as archive:
            with archive.open("task3_person1_handoff/data/qwen_initial_2691.jsonl") as handle:
                cached = json.loads(next(handle))
            with archive.open("task3_person1_handoff/data/eval_2691.jsonl") as handle:
                row = next(json.loads(line) for line in handle if str(json.loads(line)["sample_id"]) == str(cached["id"]))
        example = {"question_id": str(cached["id"]), "question": row["question"], "ctxs": row["ctxs"]}
        messages = frozen.initial_messages(example)
        self.assertEqual(messages, [{"role": "system", "content": cached["prompt"]["system_prompt"]},
                                    {"role": "user", "content": cached["prompt"]["user_prompt"]}])

    def test_success_and_new_client_resumes_without_http(self):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=completion())
        first = self.client(handler).generate_initial(self.example)
        second = self.client(handler).generate_initial(self.example)
        self.assertEqual(len(requests), 1)
        self.assertEqual(first["answer"], "London")
        self.assertEqual(requests[0]["max_tokens"], 384)
        self.assertEqual(requests[0]["temperature"], 0)
        self.assertEqual(requests[0]["top_p"], 1)
        self.assertNotIn("MUST_NOT_ENTER_PROMPT", json.dumps(requests))
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["timing"]["http_attempt_count"], 0)
        self.assertEqual(second["request_usage"]["total_tokens"], 0)
        self.assertEqual(second["usage"]["total_tokens"], 23)

    def test_revision_uses_frozen_prompt_and_decoding(self):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=completion())
        client = self.client(handler)
        result = client.revise_answer(self.example, "Previous raw response", "Offline fixture feedback", revision=1)
        self.assertEqual(requests[0]["messages"], frozen.protocol().revision.answer_messages(frozen.safe_example(self.example), "Previous raw response", "Offline fixture feedback"))
        self.assertEqual(requests[0]["max_tokens"], 512)
        self.assertNotIn("top_p", requests[0])
        self.assertEqual(result["revision"], 1)
        with self.assertRaises(ValueError):
            client.revise_answer(self.example, "Previous", "Feedback", revision=4)
        self.assertEqual(len(requests), 1)

    def test_transient_retry_is_single_layer_with_exponential_wait(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(503, json={"error": {"message": "offline transient", "type": "server_error"}}) if len(calls) < 3 else httpx.Response(200, json=completion())
        with patch("qwen_generator_client.time.sleep") as sleeper, patch("qwen_generator_client.random.uniform", return_value=0):
            result = self.client(handler).generate_initial(self.example)
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], [4, 8])
        self.assertEqual(result["timing"]["http_attempt_count"], 3)
        self.assertEqual(result["timing"]["retry_count"], 2)

    def test_authentication_failure_never_retries_or_leaks(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(401, json={"error": {"message": self.secret, "type": "authentication_error"}})
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            with self.assertRaises(QwenRequestError) as error:
                self.client(handler).generate_initial(self.example)
        self.assertEqual(len(calls), 1)
        persisted = "".join(path.read_text(encoding="utf-8") for path in self.path.rglob("*") if path.is_file())
        self.assertNotIn(self.secret, persisted + captured.getvalue() + str(error.exception))

    def test_timeout_is_retried_without_sdk_hidden_retries(self):
        calls = []
        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ReadTimeout("offline timeout", request=request)
            return httpx.Response(200, json=completion())
        with patch("qwen_generator_client.time.sleep"):
            result = self.client(handler).generate_initial(self.example)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["timing"]["retry_count"], 1)

    def test_changed_request_cannot_reuse_old_response_and_corrupt_cache_is_preserved(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=completion())
        client = self.client(handler)
        client.generate_initial(self.example)
        client.generate_initial({**self.example, "question": "Different fixture question"})
        self.assertEqual(len(calls), 2)
        cache = next(path for path in self.path.rglob("*.json") if json.loads(path.read_text(encoding="utf-8"))["request"]["payload"]["messages"] == frozen.initial_messages(self.example))
        cache.write_text("corrupt test fixture", encoding="utf-8")
        with self.assertRaises(QwenCacheError):
            client.generate_initial(self.example)
        self.assertEqual(cache.read_text(encoding="utf-8"), "corrupt test fixture")
        self.assertEqual(len(calls), 2)

    def test_missing_environment_key_stops_before_sdk_construction(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}), patch("qwen_generator_client.OpenAI") as sdk:
            with self.assertRaises(ValueError):
                QwenGeneratorClient(self.path)
        sdk.assert_not_called()

    def test_cache_keys_include_ids_documents_prompt_model_and_decoding(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=completion())
        client = self.client(handler)
        client.generate_initial(self.example, submission_id="submission-a")
        changed = {**self.example, "ctxs": [dict(doc) for doc in self.example["ctxs"]]}
        changed["ctxs"][0]["doc_id"] = "different-id-same-content"
        client.generate_initial(changed, submission_id="submission-a")
        client.generate_initial(self.example, submission_id="submission-b")
        self.assertEqual(len(calls), 3)
        required = {"submission_id", "question_id", "model_id", "prompt_sha256", "retrieved_document_ids_sha256", "decoding_sha256"}
        for file in self.path.rglob("*.json"):
            self.assertTrue(required <= json.loads(file.read_text(encoding="utf-8"))["request"].keys())

    def test_concurrent_same_question_has_one_request(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=completion())
        client = self.client(handler)
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(lambda _: client.generate_initial(self.example), range(3)))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(row["cache_hit"] for row in rows), 2)
        for line in (self.path / "request_events.jsonl").read_text(encoding="utf-8").splitlines():
            json.loads(line)


if __name__ == "__main__":
    unittest.main()
