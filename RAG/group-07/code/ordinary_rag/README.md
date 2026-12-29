# Ordinary RAG

统一 2WikiMultiHopQA 数据结构、固定 Top-10 文档和训练/验证/评测划分；通过 Qwen2.5-7B-Instruct API 生成回答，按 JSONL 保存推理记录。

## 运行
在仓库根目录安装基础依赖后，将 train.json、test.json、demos.json 放入 rag/，进入 rag/ 运行：

    python ../ordinary_rag/data_processor_api.py
    python ../ordinary_rag/siliconflow_initial_rag.py --data_jsonl processed_data/test_eval_api.jsonl --output_log logs/qwen_initial_test_eval_3000.jsonl

训练集初始回答使用 processed_data/train_api.jsonl 和 logs/qwen_initial_train_10000.jsonl。模型与限流参数由原推理脚本管理。
