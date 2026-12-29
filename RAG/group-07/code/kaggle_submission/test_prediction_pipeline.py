"""Offline prediction-pipeline unit tests using controlled fixtures."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import tempfile
import unittest
from unittest.mock import patch

import run_predictions as runner
import submission_validation as validation
from qwen_generator_client import RequestLimiter


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".pipeline-unit-test-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.template = [{"id": str(i), "answer": "unknown"} for i in range(2)]
        self.mapping = {str(i): {"question_id": str(i), "question": f"Offline fixture {i}", "documents": [{"rank": rank, "doc_id": f"fixture-{rank}", "title": "Fixture", "text": "Offline fixture evidence"} for rank in range(1, 11)]} for i in range(2)}
        self.records = [{"submission_id": sid, "question_id": sid, "question": item["question"],
                         "retrieved_document_ids": [d["doc_id"] for d in item["documents"]],
                         "initial_answer": "Final Answer: Fixture, with comma", "final_answer": "Fixture, with comma",
                         "input_tokens": 10, "output_tokens": 5, "inference_time": 1.0, "request_status": "success"} for sid, item in self.mapping.items()]

    def test_deterministic_sample_covers_lengths_and_structures(self):
        template, mapping, _ = runner.verified_inputs()
        first = runner.select_pilot(template, mapping)
        self.assertEqual(first, runner.select_pilot(list(template), dict(reversed(list(mapping.items())))))
        self.assertEqual(len({row["submission_id"] for row in first["selected"]}), 20)
        self.assertEqual(len({row["length_quartile"] for row in first["selected"]}), 4)
        self.assertEqual(len({row["structure"] for row in first["selected"]}), 5)

    def test_rate_limiter_waits_and_settles_actual_tokens(self):
        now = [0.0]
        waits = []
        def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds
        with patch("qwen_generator_client.time.monotonic", side_effect=lambda: now[0]), patch("qwen_generator_client.time.sleep", side_effect=sleep):
            limiter = RequestLimiter(2, 100)
            first = limiter.acquire(80)
            limiter.settle(first, {"total_tokens": 10})
            limiter.acquire(80)
            limiter.acquire(1)
        self.assertEqual(waits, [60.0])

    def test_full_mode_needs_explicit_confirmation_before_api(self):
        class Args:
            mode="full";confirm_full_run=False;concurrency=2;batch_size=5;rpm=30;tpm=45000;plan_only=False
        template = [{"id": str(i)} for i in range(20)]
        with patch.object(runner, "verified_inputs", return_value=(template, {}, {})), patch.object(runner, "select_pilot", return_value={"selected": template}), patch.object(runner, "QwenGeneratorClient") as client:
            with self.assertRaises(ValueError): runner.run(Args())
        client.assert_not_called()

    def test_export_refuses_incomplete_without_creating_final_files(self):
        with patch.object(runner, "EXPECTED_ROWS", 2):
            with self.assertRaises(ValueError): runner.export_submission(self.template, self.mapping, self.records[:1], self.root)
        self.assertFalse((self.root / "submission.csv").exists())

    def test_atomic_export_quotes_answers_and_validation_rejects_tampering(self):
        with patch.object(runner, "EXPECTED_ROWS", 2), patch.object(validation, "EXPECTED_ROWS", 2), patch.object(runner, "write_validation_result", return_value=True):
            runner.export_submission(self.template, self.mapping, self.records, self.root)
            result = validation.validate_outputs(self.template, self.mapping, self.root / "submission.csv", self.root / "submission_predictions.jsonl")
            self.assertEqual(result, 2)
            text = (self.root / "submission.csv").read_text(encoding="utf-8")
            self.assertIn('"Fixture, with comma"', text)
            (self.root / "submission.csv").write_text(text.replace("0,", "1,", 1), encoding="utf-8")
            with self.assertRaises(ValueError): validation.validate_outputs(self.template, self.mapping, self.root / "submission.csv", self.root / "submission_predictions.jsonl")

    def test_unknown_export_requires_exact_authorization_and_preserves_failure(self):
        failed = self.records[1]
        failed.update(request_status="invalid_or_incomplete", final_answer=None)
        with patch.object(runner, "EXPECTED_ROWS", 2), patch.object(validation, "EXPECTED_ROWS", 2), patch.object(runner, "write_validation_result", return_value=True):
            for unauthorized in ((), ("0",)):
                with self.assertRaises(ValueError):
                    runner.export_submission(self.template, self.mapping, self.records, self.root, unknown_ids=unauthorized)
            self.assertFalse((self.root / "submission.csv").exists())
            runner.export_submission(self.template, self.mapping, self.records, self.root, unknown_ids=("1",))
            csv_path, predictions_path = self.root / "submission.csv", self.root / "submission_predictions.jsonl"
            self.assertEqual(validation.read_csv(csv_path)[1], {"id": "1", "answer": "Unknown"})
            saved = json.loads(predictions_path.read_text(encoding="utf-8").splitlines()[1])
            self.assertEqual(saved, {**failed, "submission_answer": "Unknown"})
            with self.assertRaises(ValueError):
                validation.validate_outputs(self.template, self.mapping, csv_path, predictions_path)
            self.assertEqual(validation.validate_outputs(self.template, self.mapping, csv_path, predictions_path, unknown_ids=("1",)), 2)

    def test_validation_markdown_has_only_artifact_checks(self):
        template_path, test_path = self.root / "sample.csv", self.root / "test.json"
        with template_path.open("w", encoding="utf-8", newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=["id","answer"]);writer.writeheader();writer.writerows(self.template)
        raw = [{"id": int(sid), "question": item["question"], "ctxs": [{"id": d["doc_id"], "title": d["title"], "text": d["text"]} for d in item["documents"]]} for sid,item in self.mapping.items()]
        test_path.write_text(json.dumps(raw),encoding="utf-8")
        with patch.object(runner,"EXPECTED_ROWS",2),patch.object(validation,"EXPECTED_ROWS",2),patch.object(runner,"write_validation_result",return_value=True):
            runner.export_submission(self.template,self.mapping,self.records,self.root)
        report=self.root/'validation.md'
        with patch.object(validation,"EXPECTED_ROWS",2):
            self.assertTrue(validation.write_validation_result(template_path,test_path,self.root/'submission.csv',self.root/'submission_predictions.jsonl',report))
        body=report.read_text(encoding='utf-8')
        for word in ('SFT','PPO','Qwen','训练','模型','Critic'):
            self.assertNotIn(word,body)
        self.assertIn('最终验证结果：通过',body)

    def test_estimates_count_reported_usage_even_for_invalid_output(self):
        self.records[0]['request_status']='invalid_or_incomplete'
        price={'verified':True,'model':runner.MODEL,'verified_at':datetime.now(timezone.utc).isoformat(),'input_price_per_million':2,'output_price_per_million':3,'currency':'CNY'}
        (self.root/'siliconflow_pricing.json').write_text(json.dumps(price),encoding='utf-8')
        with patch.object(runner,'OUTPUT',self.root):
            result=runner.estimates(self.records,10,2,30,45000,[])
        self.assertEqual(result['valid_predictions'],1)
        self.assertEqual(result['token_measurement_questions'],2)
        self.assertEqual(result['input_tokens'],20)
        self.assertEqual(result['output_tokens'],10)
        expected=(result['budget_input_tokens']*2+result['budget_output_tokens']*3)/1000000
        self.assertAlmostEqual(result['pricing']['estimated_currency_cost'],expected)

    def test_unverified_price_has_no_invented_currency_cost(self):
        with patch.object(runner,'OUTPUT',self.root):
            result=runner.estimates(self.records,10,2,30,45000,[])
        self.assertIsNone(result['pricing']['estimated_currency_cost'])


if __name__ == "__main__":
    unittest.main()
