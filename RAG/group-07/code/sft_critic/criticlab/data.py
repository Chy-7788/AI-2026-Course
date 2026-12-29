from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path


def read_rows(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as handle:
        if path.suffix == ".json":
            yield from json.load(handle)
        else:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"Invalid JSON: {path}:{number}") from error


def normalize(text):
    text = "".join(c for c in str(text).lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(answer, references):
    answer = normalize(answer)
    return bool(answer) and any(answer == normalize(reference) for reference in references)


def split_response(response):
    matches = list(re.finditer(r"^\s*Final\s+Answer\s*:\s*(.+)$", response, re.I | re.M))
    if not matches:
        return response.strip(), ""
    last = matches[-1]
    return response[:last.start()].strip(), last.group(1).strip()


def public_example(item):
    contexts = []
    for rank, doc in enumerate(item["ctxs"][:10], 1):
        if doc.get("rank", rank) != rank:
            raise ValueError("Document order must be the original ranks 1..10")
        contexts.append({"rank": rank, "doc_id": str(doc.get("doc_id", doc.get("id", rank))),
                         "title": doc.get("title", ""), "text": doc.get("text", "")})
    if len(contexts) != 10:
        raise ValueError("Exactly ten original retrieved documents are required")
    return {"id": str(item.get("sample_id", item.get("id"))), "question": item["question"],
            "ctxs": contexts}


def ground_truth(item, log):
    stored = log.get("ground_truth", {})
    answers = stored.get("answers", item.get("answers", []))
    rationale = stored.get("gold_rationale", item.get("rationale", ""))
    if not answers or not rationale:
        raise ValueError("Training requires answers and gold_rationale")
    if item.get("answers") != answers or item.get("rationale") != rationale:
        raise ValueError(f"Source and logged ground truth differ: {log['id']}")
    ranks = stored.get("positive_doc_ranks")
    if ranks is None:
        ranks = [i for i, doc in enumerate(item["ctxs"][:10], 1) if doc.get("has_answer")]
    if any(type(rank) is not int or rank not in range(1, 11) for rank in ranks):
        raise ValueError("Invalid positive_doc_ranks")
    return {"answers": list(answers), "gold_rationale": rationale,
            "positive_doc_ranks": sorted(set(ranks))}


def joined_examples(data_path, log_path, split):
    samples = {}
    for item in read_rows(data_path):
        sid = str(item.get("sample_id", item.get("id")))
        if sid in samples:
            raise ValueError(f"Duplicate source id {sid}")
        samples[sid] = item
    seen = set()
    for log in read_rows(log_path):
        sid = str(log["id"])
        if sid in seen:
            raise ValueError(f"Duplicate candidate id {sid}")
        seen.add(sid)
        item = samples[sid]
        if item.get("split") != split or log.get("split") != split:
            raise ValueError(f"Split mismatch: {sid}")
        safe = public_example(item)
        if log["question"] != safe["question"]:
            raise ValueError(f"Question mismatch: {sid}")
        if [d["doc_id"] for d in safe["ctxs"]] != [str(x) for x in log["doc_ids"]]:
            raise ValueError(f"Document mapping mismatch: {sid}")
        response = log["initial_response"]
        candidate = {"answer": response["pred_answer"],
                     "rationale": response["initial_reasoning"], "raw": response["raw_output"]}
        yield {"id": sid, "split": split, "example": safe, "candidate": candidate,
               "ground_truth": ground_truth(item, log)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
