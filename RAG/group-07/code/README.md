# 基于检索增强生成与批判反馈强化学习的多跳问答系统设计与实验研究

人工智能应用原理课程 · 第七组

本项目面向 2WikiMultiHopQA 多跳问答，实现检索增强生成、监督学习批判修正、奖励建模及 PPO 强化学习优化，建立统一评测和统计分析流程。

## 系统架构

问题与 Top-10 检索文档 → Qwen2.5-7B-Instruct 生成初始答案 → LLaMA-3.1-8B-Instruct Critic 判定与反馈 → Qwen 答案修正 → 最终答案与评测。

普通 RAG 直接输出初始答案；SFT Critic 通过监督微调学习批判反馈；PPO Critic 在 SFT 基础上结合奖励模型优化批判策略。两种批判修正系统采用最多三次答案修正及四次批判的实验设置。

## 项目目录

| 模块 | 功能 | 入口 |
|---|---|---|
| ordinary_rag/ | 2WikiMultiHopQA 数据处理、固定检索文档、普通 RAG | data_processor_api.py, siliconflow_initial_rag.py |
| sft_critic/ | 监督样本构造、LoRA 微调、批判修正 | prepare_supervision.py, train_critic.py, run_pipeline.py |
| reward_model/ | 轨迹级奖励、偏好对、RM 训练配置 | RM训练/scripts/, RM训练/configs/ |
| ppo_critic/ | PPO-LoRA、奖励桥接、价值头及消融实验 | ppo_tools/cli.py, scripts/ |
| evaluation/ | 三系统统一评测、指标统计、结果导出 | code/run_evaluation.py, code/compute_metrics.py |
| analysis/ | 配对统计、结果可视化和案例分析 | scripts/analyze_results.py, plot_results.py |
| kaggle_submission/ | 官方测试预测、批量推理、断点恢复与 CSV 校验 | run_predictions.py, submission_validation.py |
| rag/ | 数据输入与官方提交模板 | demos.json, sample_submission.csv |
| 261101/ | 原始实验数据归档的输入位置 | README.md |
| docs/ | 数据准备、复现入口及统计说明 | EXPERIMENTS.md, SOURCES.md |

## 环境配置

推荐为普通 RAG/统计分析、SFT/RM、PPO、Kaggle 分别建立 Python 环境。底层依赖按照各模块的 requirements 文件和 PPO environment 约束安装，CUDA/PyTorch 依实际 GPU 配置选择。API 访问凭据由 SILICONFLOW_API_KEY 环境变量提供。

## 使用方法

1. 按 rag/README.md 和 261101/README.md 准备原始语料、固定评测数据、模型权重及实验输入归档。
2. 运行 ordinary_rag，随后分别构造监督训练样本、训练 SFT Critic、构建奖励数据并训练 RM、使用 PPO 优化 Critic。
3. 使用 evaluation 模块读取冻结的 2,691 题数据与初始缓存，对三个系统计算 Accuracy、EM、修正次数与时间。
4. 使用 analysis 模块生成统计表、可视化和典型案例。
5. 使用 kaggle_submission 模块为官方 12,576 道无标签问题生成 id,answer 两列预测文件。

每个模块的 README 给出数据依赖和对应入口。代码、配置、输入清单与示例构成课程源码提交；模型权重和大规模数据通过对应模块所列输入准备方式加载。实验指标见 docs/EXPERIMENTS.md。
