"""Conservative consistency checks; rejected semantic labels are not invented."""
import re

from .data import normalize


def exclusion_reason(row, manual_reviews):
    if row["id"] in manual_reviews:
        return "manual_review: " + manual_reviews[row["id"]]
    assessment = row["assessment"]
    if assessment["reference_conflict"].strip():
        return "Reference/evidence conflict flagged during annotation; the supervision is uncertain"
    if not assessment["answer_correct"]:
        candidate = normalize(row["candidate"]["answer"])
        for reference in row["ground_truth"]["answers"]:
            gold = normalize(reference)
            if min(len(candidate), len(gold)) >= 4 and (candidate in gold or gold in candidate):
                return "Exact-match failure may be a valid answer variant; do not force a Bad target"
    comparison = assessment["rationale_comparison"].lower()
    if row["label"] == "Good" and re.search(r"\b(incorrect(?:ly)?|wrong|unsupported|invalid|contradicts?)\b", comparison):
        return "Good flags contradict a negative factual assessment in the rationale comparison"
    feedback = assessment["feedback"].lower()
    if assessment["answer_correct"] and any(phrase in feedback for phrase in (
        "candidate answer is incorrect", "candidate answer is wrong", "final answer is incorrect", "final answer is wrong")):
        return "The feedback calls a reference-matching final answer wrong"
    if any(int(rank) not in range(1, 11) for rank in re.findall(r"\bDocument\s+(\d+)\b", assessment["feedback"], re.I)):
        return "The feedback cites a nonexistent document number"
    if any(marker in assessment["feedback"] for marker in ("ground_truth", "standard rationale", "reference rationale")):
        return "Feedback depends on a reference that will not be visible during inference"
    return None
