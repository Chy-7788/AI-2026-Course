# -*- coding: utf-8 -*-
"""
任务5-6 公共打分函数：答案匹配(EM/F1) 与 证据支持打分。

纯 Python 标准库，无任何第三方依赖。被 parse_trajectory / reward_calculator /
build_preference_prototype / run_selfcheck 共用。

"""
from __future__ import annotations

import re
import string
from typing import List, Sequence

_PUNCT = set(string.punctuation)
_FINAL_RE = re.compile(r"^\s*Final\s+Answer\s*:\s*(.+)$", re.I | re.M)
_DOC_RE = re.compile(r"Document\s+(\d{1,2})", re.I)


def normalize(text) -> str:
    """小写、去标点、去冠词，用于 EM 与分词比较。"""
    text = "".join(c for c in str(text).lower() if c not in _PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def tokenize(text) -> List[str]:
    return normalize(text).split()


def exact_match(pred, refs: Sequence[str]) -> bool:
    """Exact Match：规范化后与任一标准答案完全相等。"""
    p = normalize(pred)
    return bool(p) and any(p == normalize(r) for r in refs)


def _f1_pair(tokens_a: List[str], tokens_b: List[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    a_set, b_set = set(tokens_a), set(tokens_b)
    inter = a_set & b_set
    if not inter:
        return 0.0
    prec = len(inter) / len(a_set)
    rec = len(inter) / len(b_set)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred, refs: Sequence[str]) -> float:
    """Token 级 F1：取与任一标准答案的最大 F1（SQuAD 风格）。"""
    pa = tokenize(pred)
    if not pa:
        return 0.0
    return max(_f1_pair(pa, tokenize(r)) for r in refs)


def split_final_answer(text):
    """
    把模型输出拆成 (reasoning, pred_answer)。
    取最后一次出现的 "Final Answer: xxx" 作为答案（与上游 split_response 一致）。
    """
    text = (text or "").strip()
    matches = list(_FINAL_RE.finditer(text))
    if not matches:
        return text, ""
    last = matches[-1]
    return text[:last.start()].strip(), last.group(1).strip()


def extract_doc_citations(text) -> set:
    """提取文本中引用的 "Document N" 编号（N 限制在 1~10）。"""
    if not text:
        return set()
    return {int(x) for x in _DOC_RE.findall(text) if 1 <= int(x) <= 10}


def evidence_scores(reasoning, gold_rationale) -> dict:
    """
    证据支持打分：候选推理引用的文档 vs gold_rationale 引用的文档。
    返回 precision / recall / f1，以及两边的引用编号集合（便于调试）。
    """
    if not gold_rationale:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "cited": set(), "relevant": set()}
    cited = extract_doc_citations(reasoning)
    relevant = extract_doc_citations(gold_rationale)
    inter = cited & relevant
    prec = len(inter) / len(cited) if cited else 0.0
    rec = len(inter) / len(relevant) if relevant else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "cited": cited, "relevant": relevant}
