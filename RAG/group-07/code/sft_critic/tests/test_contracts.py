import unittest

from criticlab.data import public_example
from criticlab.loop import refine, verdict
from criticlab.prompts import critic_messages
from prepare_supervision import parse_annotation
from criticlab.audit import exclusion_reason


def sample():
    return {"sample_id": "held_out", "question": "Which entity was born earlier?",
            "ctxs": [{"rank": i, "doc_id": str(i), "title": f"Entity {i}", "text": f"Evidence {i}"}
                     for i in range(1, 11)], "answers": ["SECRET_ANSWER"],
            "rationale": "SECRET_RATIONALE", "positive_doc_ranks": [7]}


class Fake:
    def __init__(self, texts):
        self.texts, self.calls = iter(texts), []

    def complete(self, messages, max_new_tokens):
        self.calls.append(messages)
        return {"text": next(self.texts), "finish_reason": "stop"}


class Contracts(unittest.TestCase):
    def test_repair_and_accept(self):
        answer = Fake(["Document 2 establishes the corrected date.\nFinal Answer: Fixed"])
        critic = Fake(["[Bad] Check the date given in Document 2.", "[Good]"])
        result = refine(sample(), answer, critic, initial="Old reasoning.\nFinal Answer: Wrong")
        self.assertEqual((result["final_answer"], result["revision_count"], result["stop_reason"]), ("Fixed", 1, "good"))
        self.assertTrue(result["accepted"])

    def test_limit_is_three_revisions_and_four_critiques(self):
        answer = Fake([f"Reason {i}\nFinal Answer: {i}" for i in range(3)])
        critic = Fake(["[Bad] Correct the entity using Document 1."] * 4)
        result = refine(sample(), answer, critic, initial="Reason\nFinal Answer: X")
        self.assertEqual(len(answer.calls), 3)
        self.assertEqual(len(critic.calls), 4)
        self.assertEqual(result["stop_reason"], "max_revisions")
        self.assertFalse(result["accepted"])

    def test_gold_never_enters_either_model(self):
        answer, critic = Fake(["New\nFinal Answer: Revised"]), Fake(["[Bad] Recheck the evidence in Document 1.", "[Good]"])
        refine(sample(), answer, critic, initial="Original\nFinal Answer: First")
        text = str(answer.calls + critic.calls)
        self.assertNotIn("SECRET_ANSWER", text)
        self.assertNotIn("SECRET_RATIONALE", text)
        self.assertNotIn("positive_doc_ranks", text)

    def test_malformed_and_truncated_good_do_not_accept(self):
        for text, reason in [("[Good] extra text", "stop"), ("[Bad]", "stop"), ("[Good]", "length")]:
            self.assertEqual(verdict(text, reason)[0], "Invalid")

    def test_answer_right_rationale_wrong_is_bad(self):
        import json
        assessment = {"rationale_correct": False, "evidence_consistent": False,
            "rationale_comparison": "The candidate reverses the standard birth year comparison.",
            "reference_conflict": "", "feedback": "Keep the answer but correct the reversed comparison using Document 2."}
        _, label = parse_annotation(json.dumps(assessment), True)
        self.assertEqual(label, "Bad")
        assessment.update(rationale_correct=True, evidence_consistent=True)
        with self.assertRaises(ValueError):
            parse_annotation(json.dumps(assessment), True)

    def test_retrieval_order_is_preserved(self):
        item = sample()
        item["ctxs"][0], item["ctxs"][1] = item["ctxs"][1], item["ctxs"][0]
        with self.assertRaises(ValueError):
            public_example(item)

    def test_contradictory_good_is_quarantined(self):
        row = {"id": "x", "label": "Good", "assessment": {"answer_correct": True,
            "reference_conflict": "", "rationale_comparison": "The candidate incorrectly identifies the director.", "feedback": ""}}
        self.assertIsNotNone(exclusion_reason(row, {}))

    def test_answer_variant_is_not_forced_into_bad_supervision(self):
        row = {"id": "train_96981", "label": "Bad",
               "candidate": {"answer": "New York City, New York, USA"},
               "ground_truth": {"answers": ["New York"]},
               "assessment": {"answer_correct": False, "reference_conflict": ""}}
        self.assertIsNotNone(exclusion_reason(row, {}))
        self.assertEqual(row["label"], "Bad")  # Quarantine; never invent a Good label.


if __name__ == "__main__":
    unittest.main()
