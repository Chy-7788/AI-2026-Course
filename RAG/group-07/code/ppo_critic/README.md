# PPO Critic

模块贡献：刘然。以合并 SFT LoRA 的 LLaMA-3.1-8B-Instruct 为策略基座，利用独立奖励模型进行 PPO-LoRA 优化。实现奖励桥接、轨迹级奖励、价值头、训练监控及证据项消融。

- ppo_tools/：训练控制、数据对齐、策略加载、奖励计算、评测接口。
- scripts/：数据与基座准备、训练入口、检查点评测、价值头实验和消融实验。
- configs/：训练、奖励及对照实验配置。
- environment/：PPO 运行依赖约束。
- models/：模型配置、适配器配置及来源信息。
- MODEL_DEPENDENCIES.json：原始模型依赖与路径。

根据实际服务器配置安装 environment/constraints-ppo.txt 或 constraints-ppo5090.txt 对应依赖，按配置准备 Llama-3.1-8B-Instruct、critic_sft_merged、SFT/RM adapter 和 PPO 训练数据。进入本目录查看入口：

    python -m ppo_tools.cli --help
    python scripts/ppo_revision_v2.py --help

scripts/start_fast_full_ppo.py、scripts/start_full_ppo.py 提供原训练流程，scripts/evaluate_saved_checkpoints.py 提供检查点评测。最终统一评测采用 checkpoint-275（550 次优化更新）。PPO 对 SFT 的开发集和统一评测分别使用各自运行记录。
