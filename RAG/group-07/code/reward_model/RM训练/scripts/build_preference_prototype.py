# -*- coding: utf-8 -*-
"""
任务6：从多轮轨迹构造偏好对（chosen / rejected）。


偏好对定义（同一样本内，对两个不同轮次的答案排序）：
  - chosen   = 质量分更高的一轮答案（f1 为主、证据为辅、EM 兜底）
  - rejected = 质量分更低的一轮答案
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json

from metrics import exact_match, token_f1, evidence_scores
from parse_trajectory import parse_evaluation


def round_quality(s) -> float:
    """偏好排序用的质量分：F1 为主、证据 F1 为辅、EM 兜底。"""
    return 0.5 * s["f1"] + 0.3 * s["evidence_f1"] + 0.2 * float(s["em"])


def build_preference_pairs(trajs) -> tuple:
    pairs = []
    no_pair = 0
    for t in trajs:
        gold = t.get("gold_answers") or []
        gr = t.get("gold_rationale", "")
        answers = [a for a in t.get("turns", []) if a["kind"] == "answer"]
        if len(answers) < 2:
            no_pair += 1
            continue
        scored = []
        for a in answers:
            s = {
                "em": exact_match(a["pred_answer"], gold),
                "f1": token_f1(a["pred_answer"], gold),
                "evidence_f1": evidence_scores(a["reasoning"], gr)["f1"],
            }
            scored.append({**a, **s})
        scored.sort(key=round_quality, reverse=True)
        best, worst = scored[0], scored[-1]
        if round_quality(best) <= round_quality(worst):
            no_pair += 1
            continue
        pairs.append({
            "sample_id": t["sample_id"],
            "question": t["question"],
            "doc_rank_mapping": t.get("document_mapping", {}),
            "chosen": best["text"],
            "rejected": worst["text"],
            "chosen_round": best["round"],
            "rejected_round": worst["round"],
            "reward_detail": {
                "chosen_f1": best["f1"],
                "rejected_f1": worst["f1"],
                "chosen_evidence": best["evidence_f1"],
                "rejected_evidence": worst["evidence_f1"],
                "chosen_em": best["em"],
                "rejected_em": worst["em"],
            },
        })
    return pairs, no_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", default=str(Path(__file__).resolve().parents[3] / "sft_critic/results_full/evaluation.jsonl"))
    parser.add_argument("--log", default=str(Path(__file__).resolve().parents[3] / "rag/logs/qwen_initial_test_eval_3000.jsonl"))
    parser.add_argument("--out", default="preference_pairs_prototype.jsonl")
    args = parser.parse_args()

    trajs = parse_evaluation(args.eval, args.log)
    pairs, no_pair = build_preference_pairs(trajs)
    print(f"轨迹总数={len(trajs)}  可配对={len(pairs)}  无法配对(单轮/无区分度)={no_pair}")
    print(f"-> 可配对 {len(pairs)} 对（单轮停止/无区分度无法配对 {no_pair} 条）。"
          f"如需更多偏好对，可增加 rollout 条数。")

    with open(args.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    if pairs:
        print("\n示例偏好对：")
        p = pairs[0]
        print(f"  sample={p['sample_id']}  chosen_round={p['chosen_round']} "
              f"rejected_round={p['rejected_round']}")
        print(f"  chosen   pred_f1={p['reward_detail']['chosen_f1']:.3f} "
              f"evidence={p['reward_detail']['chosen_evidence']:.3f}")
        print(f"  rejected pred_f1={p['reward_detail']['rejected_f1']:.3f} "
              f"evidence={p['reward_detail']['rejected_evidence']:.3f}")
    print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
