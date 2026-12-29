# 奖励函数与 RM 训练

metrics.py、parse_trajectory.py、reward_calculator.py 实现轨迹处理与奖励计算；build_preference_prototype.py 构造偏好对，convert_to_lf_rm.py 生成 LLaMA-Factory 训练数据，run_selfcheck.py 与 verify_rollout.py 核对数据结构。

使用 SFT 评测轨迹、Qwen 初始回答及固定测试数据作为输入。脚本支持 --eval、--log、--data 等命令行参数。

    python scripts/build_preference_prototype.py --eval /path/to/evaluation.jsonl --log /path/to/initial.jsonl
    python scripts/convert_to_lf_rm.py --pairs preference_pairs_prototype.jsonl --data /path/to/test_eval_api.jsonl --out rm_data_prompt.jsonl

在 LLaMA-Factory 的数据配置中登记 rm_preference（ranking=true，prompt/chosen/rejected），根据实际模型位置配置 configs/train_rm.yaml，随后运行：

    llamafactory-cli train configs/train_rm.yaml

核心配置：Llama-3.1-8B-Instruct、4-bit QLoRA、rank=8、alpha=16、学习率 1e-4、最大 34 步、验证比例 0.1。
