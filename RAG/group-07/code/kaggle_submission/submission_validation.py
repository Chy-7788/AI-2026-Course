"""Validate rag-3 inputs and final artifacts; optionally write a structure-only result.

No model imports, network requests, or answer generation.
Run --inputs-only before inference; the default checks real CSV and JSONL outputs.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


EXPECTED_ROWS = 12576
PROJECT = Path(__file__).resolve().parent.parent
# Flag unusually long answer cells for review while preserving their contents.
MAX_ANSWER_CHARS = 1000
UNPARSED = re.compile(
    r"</?(?:answer|rationale|think|analysis|critique|system|assistant)\b"
    r"|\[(?:answer|rationale|critique)\]"
    r"|(?:^|\n)\s*(?:final\s*answer|rationale|analysis|critique|question|documents)\s*:"
    r"|```|<\|(?:im_start|im_end|start_header_id|end_header_id|eot_id)\|>",
    re.IGNORECASE,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["id", "answer"], f"{path}: expected columns id,answer")
        rows = list(reader)
    require(len(rows) == EXPECTED_ROWS, f"{path}: expected {EXPECTED_ROWS} rows, got {len(rows)}")
    require(all(set(row) == {"id", "answer"} for row in rows), f"{path}: malformed CSV row")
    return rows


def load_inputs(template_path, test_path):
    template = read_csv(template_path)
    ids = [row["id"] for row in template]
    require(ids == [str(i) for i in range(EXPECTED_ROWS)], "Template IDs must be 0..12575 in order")
    data = json.loads(test_path.read_text(encoding="utf-8"))
    require(isinstance(data, list) and len(data) == EXPECTED_ROWS, "Official test must contain 12576 questions")
    mapping = {}
    for item in data:
        require(isinstance(item, dict) and {"id", "question", "ctxs"} <= item.keys(), "Invalid official question schema")
        qid = str(item["id"])
        require(qid not in mapping, f"Duplicate official question ID: {qid}")
        require(isinstance(item["question"], str) and item["question"].strip(), f"Empty question: {qid}")
        require(isinstance(item["ctxs"], list) and len(item["ctxs"]) == 10, f"Missing fixed Top-10: {qid}")
        documents = []
        for rank, doc in enumerate(item["ctxs"], 1):
            require(isinstance(doc, dict) and {"id", "title", "text"} <= doc.keys(), f"Invalid document: {qid}, rank {rank}")
            require(isinstance(doc["id"], str) and doc["id"], f"Missing doc_id: {qid}, rank {rank}")
            require(isinstance(doc["title"], str) and isinstance(doc["text"], str) and doc["text"].strip(), f"Missing document text: {qid}, rank {rank}")
            # Only supplied document content enters the mapping; ignore has_answer and labels.
            documents.append({"rank": rank, "doc_id": doc["id"], "title": doc["title"], "text": doc["text"]})
        mapping[qid] = {"question_id": qid, "question": item["question"], "documents": documents}
    require(set(mapping) == set(ids), "Official question IDs do not match the submission template")
    require(len({row["question"] for row in mapping.values()}) == len(mapping), "Duplicate official question text")
    return template, mapping


def validate_answer(answer, sid):
    """Screen answer cells without changing the frozen extraction result.

    >>> validate_answer("London", "validation-example")
    >>> validate_answer("unknown", "validation-example")
    Traceback (most recent call last):
        ...
    ValueError: Unknown placeholder: validation-example
    >>> validate_answer("Final Answer: London", "validation-example")
    Traceback (most recent call last):
        ...
    ValueError: Unparsed model output requires review: validation-example
    """
    require(isinstance(answer, str) and answer.strip(), f"Missing answer: {sid}")
    require(answer.strip().casefold() != "unknown", f"Unknown placeholder: {sid}")
    require("\x00" not in answer and "\ufffd" not in answer, f"Invalid text encoding: {sid}")
    require(len(answer) <= MAX_ANSWER_CHARS, f"Unusually long answer requires review: {sid}")
    require(not UNPARSED.search(answer), f"Unparsed model output requires review: {sid}")


def unknown_answer_ids(rows):
    return {row["id"] for row in rows if isinstance(row["answer"], str) and row["answer"].strip().casefold() == "unknown"}


def validate_outputs(template, mapping, submission_path, predictions_path, *, unknown_ids=()):
    rows = read_csv(submission_path)
    ids = [row["id"] for row in template]
    require([row["id"] for row in rows] == ids, "Submission IDs or their order differ from the template")
    require(len({row["id"] for row in rows}) == EXPECTED_ROWS, "Duplicate submission IDs")
    unknown_ids = set(unknown_ids)
    require(unknown_answer_ids(rows) == unknown_ids, "Unknown answer IDs do not match the authorized IDs")
    for row in rows:
        if row["id"] in unknown_ids:
            require(row["answer"] == "Unknown", f"Expected literal Unknown: {row['id']}")
        else:
            validate_answer(row["answer"], row["id"])

    fields = {"submission_id", "question_id", "question", "retrieved_document_ids", "initial_answer", "final_answer", "input_tokens", "output_tokens", "inference_time", "request_status"}
    predictions = {}
    with predictions_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            require(line.strip(), f"Blank prediction line: {line_number}")
            record = json.loads(line)
            require(isinstance(record, dict) and fields <= record.keys(), f"Missing prediction fields at line {line_number}")
            sid = str(record["submission_id"])
            require(sid in mapping and sid not in predictions, f"Unexpected or duplicate prediction ID: {sid}")
            require(isinstance(record["question_id"], str) and record["question_id"] == mapping[sid]["question_id"], f"Question ID mapping mismatch: {sid}")
            require(record["question"] == mapping[sid]["question"], f"Question mapping mismatch: {sid}")
            require(record["retrieved_document_ids"] == [doc["doc_id"] for doc in mapping[sid]["documents"]], f"Document mapping mismatch: {sid}")
            if sid in unknown_ids:
                require(record["request_status"] in {"failed", "api_failed", "invalid_or_incomplete"} and record.get("submission_answer") == "Unknown",
                        f"Unknown must correspond to a recorded prediction failure: {sid}")
                predictions[sid] = record["submission_answer"]
                continue
            require(record["request_status"] == "success", f"Unresolved prediction failure: {sid}")
            require(isinstance(record["initial_answer"], str) and record["initial_answer"].strip(), f"Missing initial answer: {sid}")
            validate_answer(record["final_answer"], sid)
            require(all(type(record[key]) is int and record[key] >= 0 for key in ("input_tokens", "output_tokens")), f"Missing token counts: {sid}")
            elapsed = record["inference_time"]
            require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0, f"Invalid inference_time in seconds: {sid}")
            predictions[sid] = record["final_answer"]
    require(set(predictions) == set(ids), "Not every official test question has exactly one prediction record")
    require(all(row["answer"] == predictions[row["id"]] for row in rows), "CSV answers differ from saved submission answers")
    return len(predictions)


def write_validation_result(template_path, test_path, submission_path, predictions_path, report_path, *, unknown_ids=()):
    """The requested Markdown describes only the final artifact and its coverage."""
    checks = []
    def check(name, condition):
        checks.append((name, "通过" if condition else "未通过"))
        return condition
    exists = all(path.is_file() for path in (template_path, test_path, submission_path, predictions_path))
    check("模板、测试输入、CSV 和逐题预测文件存在", exists)
    passed = False
    if exists:
        try:
            with submission_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames
                rows = list(reader)
            check("CSV 可按 UTF-8 重新打开和解析", True)
            check("数据记录数等于 12576", len(rows) == EXPECTED_ROWS)
            check("列名、列顺序严格为 id,answer，无额外列", columns == ["id", "answer"] and all(set(row) == {"id", "answer"} for row in rows))
            ids = [row.get("id") for row in rows]
            check("ID 唯一", len(set(ids)) == len(ids))
            template, mapping = load_inputs(template_path, test_path)
            official_ids = [row["id"] for row in template]
            check("ID 集合与官方模板完全一致", set(ids) == set(official_ids))
            check("ID 顺序与官方模板完全一致", ids == official_ids)
            check("没有空答案", all(isinstance(row.get("answer"), str) and row["answer"].strip() for row in rows))
            unknown_ids = set(unknown_ids)
            unknown_label = "、".join(sorted(unknown_ids))
            check(f"Unknown 仅限授权 ID：{unknown_label}" if unknown_ids else "没有未解决的 unknown 占位符",
                  unknown_answer_ids(rows) == unknown_ids)
            count = validate_outputs(template, mapping, submission_path, predictions_path, unknown_ids=unknown_ids)
            check(f"每个官方 ID 对应一条记录，CSV 与逐题文件一致（{count - len(unknown_ids)} 条有效预测，{len(unknown_ids)} 条 Unknown）",
                  count == EXPECTED_ROWS)
            passed = all(result == "通过" for _, result in checks)
        except (OSError, ValueError, TypeError, KeyError, csv.Error):
            check("文件结构、ID 对应关系及预测完整性联合检查", False)
    text = "# 提交文件验证\n\n" + f"CSV 文件：`{submission_path.name}`。\n\n" + "| 检查项 | 结果 |\n|---|---|\n"
    text += "".join(f"| {name} | {result} |\n" for name, result in checks)
    text += f"\n最终验证结果：{'通过' if passed else '未通过'}。\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=report_path.parent, prefix=".validation-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, report_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=PROJECT / "rag/sample_submission.csv")
    parser.add_argument("--test", type=Path, default=PROJECT / "rag/test.json")
    parser.add_argument("--submission", type=Path, default=Path(__file__).resolve().parent / "submission.csv")
    parser.add_argument("--predictions", type=Path, default=Path(__file__).resolve().parent / "submission_predictions.jsonl")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "submission_validation.md")
    parser.add_argument("--inputs-only", action="store_true", help="Validate official inputs without requiring predictions")
    parser.add_argument("--allow-unknown-id", action="append", default=[], help="Explicitly authorized ID with a recorded failure; repeat for each ID")
    args = parser.parse_args()
    template, mapping = load_inputs(args.template, args.test)
    print(f"INPUTS PASS: {len(template)} template IDs, {len(mapping)} official questions, fixed Top-10; question_id is string.")
    if args.inputs_only:
        print("Predictions were not generated or validated. No model requests or file writes.")
        return
    require(write_validation_result(args.template, args.test, args.submission, args.predictions, args.report, unknown_ids=args.allow_unknown_id), "Final submission artifact validation failed")
    print(f"SUBMISSION PASS: {EXPECTED_ROWS} rows; id,answer; exact ID order; no empty answers; {len(set(args.allow_unknown_id))} authorized Unknown values; UTF-8 CSV reread successfully.")
    print("Format and coverage validation does not establish factual correctness.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
