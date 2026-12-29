# -*- coding: utf-8 -*-
"""
把 preference_pairs.jsonl 转换成 Llama-Factory 的 Reward Model 训练格式。

Llama-Factory RM 数据格式（每条）：
    {"messages": [{"role": "user", "content": "<问题 + 10篇文档>"}],
     "chosen": "<更优回答>", "rejected": "<更差回答>"}

为了奖励模型能评估"证据支持"，prompt 里应包含问题 + 全部10篇文档正文。
文档正文从 processed_data/*.jsonl 的 ctxs 字段按 sample_id 关联（若给不到就只放问题）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path) -> list:
    path = Path(path)
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def build_doc_index(data_path):
    """从 processed_data/*.jsonl 读每个样本的 Top-10 文档正文，按 sample_id 索引。"""
    index = {}
    for row in load_jsonl(data_path):
        sid = str(row.get("sample_id", row.get("id")))
        parts = []
        for i, doc in enumerate(row.get("ctxs", [])[:10], 1):
            title = doc.get("title", "")
            text = doc.get("text", "")
            parts.append(f"Document {i} (Title: {title}):\n{text}")
        index[sid] = "\n\n".join(parts)
    return index


def build_prompt(pair, doc_index) -> str:
    question = pair.get("question", "")
    docs = doc_index.get(str(pair.get("sample_id", "")), "")
    if docs:
        return f"{docs}\n\nQuestion: {question}"
    return f"Question: {question}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="preference_pairs_prototype.jsonl")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parents[3] / "rag/processed_data/test_eval_api.jsonl"),
                        help="提供文档正文的 processed_data 文件；没有就传空字符串 --data '' 只放问题")
    parser.add_argument("--out", default="rm_data.jsonl")
    args = parser.parse_args()

    pairs = load_jsonl(args.pairs)
    doc_index = build_doc_index(args.data) if args.data else {}

    rows = []
    no_doc = 0
    for p in pairs:
        prompt = build_prompt(p, doc_index)
        if "Document" not in prompt:
            no_doc += 1
        rows.append({
            "messages": [{"role": "user", "content": prompt}],
            "chosen": p["chosen"],
            "rejected": p["rejected"],
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"转换 {len(rows)} 对 → {args.out}")
    if no_doc:
        print(f"⚠️ 其中 {no_doc} 条没关联到文档正文（prompt 只含问题）。"
              f"建议把 --data 指到正确的 processed_data 文件，RM 才能评估证据。")
    if rows:
        print("\n示例（第一条）：")
        print(json.dumps(rows[0], ensure_ascii=False, indent=2)[:800])


if __name__ == "__main__":
    main()
