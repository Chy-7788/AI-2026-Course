# Kaggle 官方测试预测

使用固定 Top-10 文档与 Qwen2.5-7B-Instruct Ordinary RAG 生成 12,576 道官方测试题的最终答案。运行支持并发、RPM/TPM 限流、缓存、重试和断点续跑；提交文件采用 id,answer 两列。

准备 rag/test.json、rag/sample_submission.csv 以及 261101/ 下的原始输入归档，配置 SILICONFLOW_API_KEY 后，在本目录安装 requirements_qwen.txt，运行：

    python run_predictions.py --mode pilot --plan-only
    python run_predictions.py --mode pilot
    python run_predictions.py --mode full --confirm-full-run --concurrency 2 --batch-size 50 --rpm 30 --tpm 45000

submission_validation.py 提供提交文件结构及 ID 覆盖率检查。frozen_protocol.py 从原始输入归档读取冻结提示词、解析规则及相关元数据。
