# -*- coding: utf-8 -*-
"""
任务6 前置：把上游 results_full/evaluation.jsonl 的 events 解析成统一多轮轨迹结构。

统一结构（每条轨迹）：
    {
      "sample_id", "question", "document_mapping",
      "gold_answers", "gold_rationale",
      "max_revisions", "revision_count", "accepted", "stop_reason",
      "turns": [
          {"kind":"answer",    "round":0, "text":..., "reasoning":..., "pred_answer":...},
          {"kind":"critique",  "round":0, "verdict":"Good|Bad|Invalid", "feedback":"..."},
          {"kind":"answer",    "round":1, ...},
          ...
      ]
    }
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from metrics import split_final_answer


def load_jsonl(path) -> list:
    path = Path(path)
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def build_gold_index(log_path):
    index = {}
    for row in load_jsonl(log_path):
        gt = row.get("ground_truth", {})
        index[str(row["id"])] = {
            "answers": gt.get("answers", []),
            "gold_rationale": gt.get("gold_rationale", ""),
        }
    return index


def parse_evaluation_line(obj, gold_index=None) -> dict:
    turns = []
    for ev in obj.get("events", []):
        stage = ev.get("stage")
        if stage == "initial_answer":
            text = ev.get("text") or (ev.get("response") or {}).get("text", "")
            reasoning, pred = split_final_answer(text)
            turns.append({"kind": "answer", "round": 0,
                          "text": text, "reasoning": reasoning, "pred_answer": pred})
        elif stage == "revision":
            text = (ev.get("response") or {}).get("text", "")
            reasoning, pred = split_final_answer(text)
            n_answers = len([t for t in turns if t["kind"] == "answer"])
            turns.append({"kind": "answer", "round": n_answers,
                          "text": text, "reasoning": reasoning, "pred_answer": pred})
        elif stage == "critique":
            verdict = ev.get("verdict", "")
            resp = (ev.get("response") or {}).get("text", "")
            feedback = resp[5:].strip() if resp.startswith("[Bad]") else ""
            turns.append({"kind": "critique", "round": ev.get("revision", 0),
                          "verdict": verdict, "feedback": feedback})

    gold = gold_index.get(str(obj["id"]), {}) if gold_index else {}
    eval_answers = (obj.get("evaluation") or {}).get("answers", [])
    return {
        "sample_id": str(obj["id"]),
        "question": obj.get("question", ""),
        "document_mapping": obj.get("document_mapping", {}),
        "gold_answers": eval_answers or gold.get("answers", []),
        "gold_rationale": gold.get("gold_rationale", ""),
        "max_revisions": obj.get("max_revisions", 3),
        "revision_count": obj.get("revision_count", 0),
        "accepted": obj.get("accepted", False),
        "stop_reason": obj.get("stop_reason", ""),
        "turns": turns,
    }


def parse_evaluation(eval_path, log_path=None) -> list:
    gold_index = build_gold_index(log_path) if log_path else None
    return [parse_evaluation_line(o, gold_index) for o in load_jsonl(eval_path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", default=str(Path(__file__).resolve().parents[3] / "sft_critic/results_full/evaluation.jsonl"))
    parser.add_argument("--log", default=str(Path(__file__).resolve().parents[3] / "rag/logs/qwen_initial_test_eval_3000.jsonl"))
    parser.add_argument("--out", default=None, help="可选：解析结果写入的 jsonl 路径")
    args = parser.parse_args()

    trajs = parse_evaluation(args.eval, args.log)
    print(f"解析到 {len(trajs)} 条轨迹")
    if not trajs:
        return
    t = trajs[0]
    print(f"\n示例轨迹 sample_id={t['sample_id']} stop={t['stop_reason']} "
          f"revision_count={t['revision_count']} accepted={t['accepted']}")
    for turn in t["turns"]:
        if turn["kind"] == "answer":
            print(f"  [round {turn['round']}] answer pred={turn['pred_answer']!r}")
        else:
            print(f"  [round {turn['round']}] critique {turn['verdict']} "
                  f"feedback={turn['feedback'][:60]!r}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for tr in trajs:
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")
        print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
