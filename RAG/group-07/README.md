# RAG（检索增强生成）｜第七组

**人工智能原理与应用（2026）课程大作业**

## 1. 项目简介

本项目为基于检索增强生成与批判反馈强化学习的多跳问答系统。面向 2WikiMultiHopQA 数据集，构建 Qwen2.5 初始回答、LLaMA-3.1 批判反馈与答案修正机制，并使用监督微调和 PPO 强化学习优化批判策略。系统支持普通 RAG、SFT Critic 与 PPO Critic 三种模式及统一评测。

## 2. 目录结构

| 目录 | 功能 |
|---|---|
| code/ordinary_rag/ | 数据预处理、Qwen 初始回答 |
| code/sft_critic/ | 监督微调、LoRA 批判与多轮修正 |
| code/reward_model/ | 轨迹级奖励计算、偏好对与 RM 训练 |
| code/ppo_critic/ | PPO-LoRA、奖励桥接、价值头和消融实验 |
| code/evaluation/ | 固定 2691 题的三系统统一评测 |
| code/analysis/ | 统计分析、可视化与案例分析 |
| code/kaggle_submission/ | 官方测试集预测与提交文件校验 |
| code/rag/、code/261101/ | 数据准备位置、示例及输入归档说明 |
| results/ | 统一评测结果与可视化 |

各模块的具体入口及配置参见 [代码项目说明](code/README.md)。

## 3. 环境配置

- Python（各模块使用对应依赖环境，Kaggle 推理环境及统计环境分别采用适配的 Python 版本）。
- GPU 训练使用 CUDA 版本的 PyTorch，具体版本按 SFT、RM、PPO 模块的依赖配置与实验设备选择。
- 生成与修正模型：Qwen2.5-7B-Instruct；批判模型：LLaMA-3.1-8B-Instruct。
- API 密钥由环境变量 SILICONFLOW_API_KEY 提供。

基础依赖：

    cd code
    python -m pip install -r requirements.txt

各模块在各自环境安装对应 requirements 文件、PPO environment 约束和模型依赖，详见 [环境与使用方法](code/README.md#环境配置)。

## 4. 数据准备与运行

按照 [数据输入说明](code/rag/README.md) 和 [实验归档说明](code/261101/README.md)，准备课程 2WikiMultiHopQA 数据、相应模型基座及权重、固定评测输入。数据和模型路径按各模块 README 指定。

### 普通 RAG

在 code/rag 目录执行：

    python ../ordinary_rag/data_processor_api.py
    python ../ordinary_rag/siliconflow_initial_rag.py --data_jsonl processed_data/test_eval_api.jsonl --output_log logs/qwen_initial_test_eval_3000.jsonl

### SFT、RM、PPO

- [SFT Critic](code/sft_critic/README.md)：监督标注、训练、批判修正和端到端流程。
- [Reward Model](code/reward_model/README.md)：轨迹奖励、偏好样本及奖励模型训练。
- [PPO Critic](code/ppo_critic/README.md)：训练配置、训练入口及检查点评测。

### 评测与统计分析

按 [统一评测说明](code/evaluation/README.md) 准备固定数据及结果，在 code/evaluation 中运行：

    python code/compute_metrics.py --output analysis/recomputed

按 [统计分析说明](code/analysis/README.md) 准备原始评测归档，从 code/analysis 中运行：

    python scripts/analyze_results.py
    python scripts/extract_cases.py
    python scripts/plot_results.py
    python scripts/build_metric_summary.py

Kaggle 官方无标签测试集的 12,576 题预测流程见 [提交预测模块](code/kaggle_submission/README.md)。

## 5. 运行结果

统一评测集包含 2,691 道有标签问题，三种模型共享 Top-10 检索文档、初始回答与评分定义。

| 系统 | Accuracy | Exact Match | 平均修正次数 | 组合 Wall (s/question) |
|---|---:|---:|---:|---:|
| Ordinary RAG | 43.1067% | 39.6878% | 0.0000 | 4.9639 |
| SFT Critic | 46.3768% | 42.4749% | 1.0015 | 14.6899 |
| PPO Critic | 46.5255% | 41.9918% | 1.3805 | 17.5815 |

Accuracy 与 EM 采用各自归一化匹配规则；组合 Wall 基于同一组 2,689 道流程共同成功题，定义为历史初始成功请求时间与已记录后处理耗时之和。完整统计口径见 [实验指标](results/metrics.md)。

### 准确率与严格匹配率

![Accuracy and Exact Match comparison](results/Fig1_accuracy_em_comparison.svg)

### 推理时间对比

![Inference time comparison](results/Fig5_inference_time_comparison.svg)
