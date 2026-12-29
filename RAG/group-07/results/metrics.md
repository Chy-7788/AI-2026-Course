# 统一评测与实验指标

2WikiMultiHopQA 有标签 test_eval 使用 2,691 个固定问题，所有系统共享 Top-10 文档与 Qwen 初始回答。Accuracy 为归一化宽松匹配，EM 为归一化严格匹配。SFT 和 PPO 采用最多 3 次修正、4 次批判。

| 系统 | Accuracy | Exact Match | 平均修正次数 | 组合 Wall (s/question) |
|---|---:|---:|---:|---:|
| Ordinary RAG | 43.1067% | 39.6878% | 0.0000 | 4.9639 |
| SFT Critic | 46.3768% | 42.4749% | 1.0015 | 14.6899 |
| PPO Critic | 46.5255% | 41.9918% | 1.3805 | 17.5815 |

组合 Wall 对应同一组 2,689 道流程共同成功题，由历史初始成功请求时间与后处理 Wall 相加得到。其余指标以完整 2,691 题为分母。

PPO 与 SFT 的 Accuracy 差值为 +0.1486 个百分点，精确双侧 McNemar p=0.850154；题级差异在该检验中未达到统计显著性。严格 EM、修正次数和时间指标提供系统权衡的补充依据。

本表由 task3_person1_handoff_2691.zip 的 results/summary.json 中记录的指标整理。官方 Kaggle 无标签测试集包含 12,576 题，由独立预测模块处理。
