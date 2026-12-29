# SFT Critic

使用 LLaMA-3.1-8B-Instruct 进行模型辅助监督标注和 LoRA 微调。监督输入为问题、Top-10 文档、候选答案与候选 rationale；监督输出为 Good/Bad 判定及反馈。参考答案及标准 rationale 用于离线标注构造与评测。有效训练样本 5,453 条、验证样本 428 条；正式流程记录 682 个优化步骤。

## 运行
在本目录安装 requirements.txt 中的依赖，并准备原始模型目录和 ordinary_rag 的 processed_data/ 与 logs/。

    python prepare_supervision.py --source ../rag --base-model /path/to/Llama-3.1-8B-Instruct --output supervision_full
    python train_critic.py --base-model /path/to/Llama-3.1-8B-Instruct --data supervision_full --output adapter_full
    python run_demo.py --source ../rag --base-model /path/to/Llama-3.1-8B-Instruct --adapter adapter_full
    python -m unittest discover -s tests -v

run_full_pipeline.py 使用本目录 source/ 下的同一输入结构，提供完整自动流程。
