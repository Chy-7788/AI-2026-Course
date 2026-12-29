: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY in the environment}"

# 【可选】如果想直接复用刚才跑完的 100 条，先复制过去作为断点起点：
# cp ./logs/qwen_initial_test_eval_mini.jsonl ./logs/qwen_initial_test_eval_3000.jsonl

# 启动推理（Mac 上用 caffeinate -i 防止锁屏断网；中途随时可按 Ctrl+C 停止，再次执行同一命令自动续跑）
caffeinate -i python siliconflow_initial_rag.py \
    --data_jsonl ./processed_data/test_eval_api.jsonl \
    --output_log ./logs/qwen_initial_test_eval_3000.jsonl

caffeinate -i python siliconflow_initial_rag.py \
    --data_jsonl ./processed_data/train_api.jsonl \
    --output_log ./logs/qwen_initial_train_10000.jsonl
