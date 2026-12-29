# -*- coding: utf-8 -*-
"""核验 rollout 轨迹文件：每行是否完整JSON、含events/question/final_answer，并给出数据概览。"""
import json, sys

def main(path):
    with open(path, encoding="utf-8") as fp:
        lines = [l for l in fp if l.strip()]
    print("总行数:", len(lines))
    bad = 0
    trajs = []
    for i, l in enumerate(lines, 1):
        try:
            d = json.loads(l)
        except Exception as e:
            bad += 1
            print(f"  行{i} JSON失败: {e}")
            continue
        if "events" in d:
            trajs.append(d)
        else:
            print(f"  行{i} 不是轨迹(可能报告): keys={list(d.keys())[:6]}")
    print("有效轨迹条数:", len(trajs), " 坏行:", bad)
    if not trajs:
        return
    # 概览
    revs = [t.get("revision_count", -1) for t in trajs]
    stops = [t.get("stop_reason") for t in trajs]
    init_em = [t.get("evaluation", {}).get("initial_exact_match") for t in trajs]
    fin_em = [t.get("evaluation", {}).get("final_exact_match") for t in trajs]
    print("修正次数分布:", {r: revs.count(r) for r in set(revs)})
    from collections import Counter
    print("停止原因:", dict(Counter(stops)))
    print("初始EM:", init_em, " 最终EM:", fin_em)
    print("示例id:", [t.get("id") for t in trajs[:5]])
    t0 = trajs[0]
    print("首条events stages:", [e.get("stage") for e in t0.get("events", [])])
    print("首条question前100字:", str(t0.get("question"))[:100])
    print("首条事件keys:", list(t0.get("events", [{}])[0].keys()))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rollout_test.jsonl")
