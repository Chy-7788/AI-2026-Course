# -*- coding: utf-8 -*-
"""
任务5：多轮轨迹奖励函数。

综合 5 个分项（每个都可独立开关，供下游任务8做消融）：
  1. final_correctness  最终答案正确性（用最终答案的 token-F1）
  2. f1_improvement     回答 F1 改善（最终F1 - 初始F1，衡量修正是否带来增益）
  3. stop_judgment      停止判断（该停时停/该继续时继续的奖励）
  4. evidence_support   证据支持（最终推理引用与 gold_rationale 的文档覆盖 F1）
  5. revision_penalty   修正次数惩罚（修正次数越多扣越多，抑制无意义反复改）

total = sum(weight * component)  被 enabled 关闭的分项不参与求和。

奖励是"轨迹级"的：一条完整轨迹得到一组分项 + 一个总分，
供下游 PPO 当作 episode 奖励、或用于构造偏好对。
"""
from __future__ import annotations
from pathlib import Path

import argparse
import json

from metrics import exact_match, token_f1, evidence_scores
from parse_trajectory import parse_evaluation

DEFAULT_WEIGHTS = {
    "final_correctness": 1.0,
    "f1_improvement": 1.0,
    "stop_judgment": 1.0,
    "evidence_support": 1.0,
    "revision_penalty": 0.5,
}


def score_answer(pred, gold_answers, reasoning, gold_rationale) -> dict:
    f1 = token_f1(pred, gold_answers)
    em = exact_match(pred, gold_answers)
    ev = evidence_scores(reasoning, gold_rationale) if gold_rationale else {"f1": 0.0}
    return {"em": em, "f1": f1, "evidence_f1": ev["f1"]}


def reward_for_trajectory(traj, weights=None, enabled=None, correct_threshold=0.999) -> dict:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    enabled = {k: True for k in DEFAULT_WEIGHTS}
    if enabled is not None:
        for k in DEFAULT_WEIGHTS:
            enabled.setdefault(k, True)

    gold = traj.get("gold_answers") or []
    gr = traj.get("gold_rationale", "")
    answers = [t for t in traj.get("turns", []) if t["kind"] == "answer"]
    scored = []
    for a in answers:
        s = score_answer(a["pred_answer"], gold, a["reasoning"], gr)
        scored.append({**a, **s})

    if not scored:
        return {"total": 0.0, "components": {}, "n_revisions": 0, "final_answer": ""}

    final = scored[-1]
    n_rev = len(scored) - 1
    is_correct = bool(final["em"]) or final["f1"] >= correct_threshold
    stopped = traj.get("stop_reason") == "good"

    comp = {}
    comp["final_correctness"] = final["f1"]
    comp["f1_improvement"] = final["f1"] - scored[0]["f1"]
    if is_correct and stopped:
        comp["stop_judgment"] = 1.0
    elif is_correct and not stopped:
        comp["stop_judgment"] = 0.5      # 答案对了但没停下来（或到上限）
    else:
        comp["stop_judgment"] = -1.0     # 答案错了（含错误停止/无效反复修正）
    comp["evidence_support"] = final["evidence_f1"]
    comp["revision_penalty"] = -float(n_rev)

    total = sum(w * comp[k] for k, w in weights.items() if enabled.get(k, True))
    return {
        "total": round(total, 4),
        "components": comp,
        "weights": weights,
        "enabled": enabled,
        "n_revisions": n_rev,
        "final_answer": final["pred_answer"],
        "per_round": scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", default=str(Path(__file__).resolve().parents[3] / "sft_critic/results_full/evaluation.jsonl"))
    parser.add_argument("--log", default=str(Path(__file__).resolve().parents[3] / "rag/logs/qwen_initial_test_eval_3000.jsonl"))
    parser.add_argument("--out", default=None, help="可选：每条轨迹的奖励结果 jsonl")
    args = parser.parse_args()

    trajs = parse_evaluation(args.eval, args.log)
    rows = []
    for t in trajs:
        rows.append({"sample_id": t["sample_id"], **reward_for_trajectory(t)})

    print(f"共 {len(rows)} 条轨迹，奖励分项统计：")
    keys = list(DEFAULT_WEIGHTS.keys())
    for k in keys:
        vals = [r["components"][k] for r in rows]
        print(f"  {k:20s} min={min(vals):+.3f}  max={max(vals):+.3f}  mean={sum(vals)/len(vals):+.3f}")
    totals = [r["total"] for r in rows]
    print(f"  {'total':20s} min={min(totals):+.3f}  max={max(totals):+.3f}  mean={sum(totals)/len(totals):+.3f}")
    print(f"  平均修正次数={sum(r['n_revisions'] for r in rows)/len(rows):.3f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
