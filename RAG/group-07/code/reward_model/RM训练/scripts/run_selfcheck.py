# -*- coding: utf-8 -*-
"""
自检脚本：验证本模块代码是否正确。分三层：

第1层  单元测试：用已知答案验证 token_f1 / exact_match / split_final_answer。
第2层  交叉核对：用上游 evaluation.jsonl 的真实轨迹，把我算的 initial/final EM、
        revision_count、stop_reason 与上游自己记录的值逐条对比，全对说明
        【解析 + EM 逻辑】与上游一致。
第3层  奖励冒烟：展示前3条轨迹的分项奖励，人工确认数值合理。

运行：python run_selfcheck.py
"""
from __future__ import annotations
from pathlib import Path

import argparse

from metrics import token_f1, exact_match, split_final_answer
from parse_trajectory import parse_evaluation, load_jsonl
from reward_calculator import reward_for_trajectory


def unit_tests() -> bool:
    ok = True

    def check(name, got, want):
        nonlocal ok
        status = "PASS" if abs(got - want) < 1e-9 else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"    [{status}] {name}: got={got:.4f} want={want:.4f}")

    check("f1 identical", token_f1("mary wright sewell", ["mary wright sewell"]), 1.0)
    check("f1 disjoint", token_f1("mary wright sewell", ["anna sewell"]), 0.4)
    check("f1 subset", token_f1("new york", ["new york city"]), 0.8)
    check("f1 empty pred", token_f1("", ["new york"]), 0.0)
    check("f1 yes", token_f1("yes", ["yes"]), 1.0)
    check("em match", float(exact_match("No", ["no"])), 1.0)
    check("em mismatch", float(exact_match("Yes", ["no"])), 0.0)
    r, a = split_final_answer("reason here\nFinal Answer: Eric Deflandre")
    good_split = r == "reason here" and a == "Eric Deflandre"
    ok = ok and good_split
    print(f"    [{'PASS' if good_split else 'FAIL'}] split_final_answer: "
          f"reasoning={r!r} answer={a!r}")
    return ok


def cross_check(eval_path, log_path) -> bool:
    trajs = parse_evaluation(eval_path, log_path)
    raw = {r["id"]: r for r in load_jsonl(eval_path)}
    em_initial = em_final = rev_ok = stop_ok = 0
    for t in trajs:
        raw_row = raw[t["sample_id"]]
        answers = [x for x in t["turns"] if x["kind"] == "answer"]
        gold = t["gold_answers"]
        init_em = exact_match(answers[0]["pred_answer"], gold) if answers else False
        fin_em = exact_match(answers[-1]["pred_answer"], gold) if answers else False
        em_initial += (init_em == raw_row["evaluation"]["initial_exact_match"])
        em_final += (fin_em == raw_row["evaluation"]["final_exact_match"])
        rev_ok += (t["revision_count"] == raw_row["revision_count"])
        stop_ok += (t["stop_reason"] == raw_row["stop_reason"])

    n = len(trajs)
    print(f"  轨迹总数 {n}")
    print(f"  [{'PASS' if em_initial==n else 'FAIL'}] initial EM 与上游一致 {em_initial}/{n}")
    print(f"  [{'PASS' if em_final==n else 'FAIL'}] final EM 与上游一致 {em_final}/{n}")
    print(f"  [{'PASS' if rev_ok==n else 'FAIL'}] revision_count 一致 {rev_ok}/{n}")
    print(f"  [{'PASS' if stop_ok==n else 'FAIL'}] stop_reason 一致 {stop_ok}/{n}")
    return em_initial == n and em_final == n and rev_ok == n and stop_ok == n


def reward_smoke(eval_path, log_path):
    trajs = parse_evaluation(eval_path, log_path)
    print("\n前3条轨迹的奖励分项（人工确认数值合理）：")
    for t in trajs[:3]:
        r = reward_for_trajectory(t)
        c = r["components"]
        print(f"  {t['sample_id']} stop={t['stop_reason']} rev={r['n_revisions']} "
              f"total={r['total']:+.3f} | corr={c['final_correctness']:.2f} "
              f"improve={c['f1_improvement']:+.2f} stop_j={c['stop_judgment']:+.1f} "
              f"evid={c['evidence_support']:.2f} rev_pen={c['revision_penalty']:+.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", default=str(Path(__file__).resolve().parents[3] / "sft_critic/results_full/evaluation.jsonl"))
    parser.add_argument("--log", default=str(Path(__file__).resolve().parents[3] / "rag/logs/qwen_initial_test_eval_3000.jsonl"))
    args = parser.parse_args()

    print("===== 第1层：单元测试（F1/EM/split） =====")
    l1 = unit_tests()
    print("===== 第2层：与上游交叉核对 =====")
    l2 = cross_check(args.eval, args.log)
    print("===== 第3层：奖励冒烟 =====")
    reward_smoke(args.eval, args.log)

    print("\n===== 总判定 =====")
    print(f"  第1层单元测试: {'[PASS]' if l1 else '[FAIL]'}")
    print(f"  第2层交叉核对: {'[PASS]' if l2 else '[FAIL]'}")
    print("  结论:", "全部通过，解析与EM逻辑与上游一致，可以继续。"
          if (l1 and l2) else "存在问题，请查看上方 FAIL 项。")


if __name__ == "__main__":
    main()
