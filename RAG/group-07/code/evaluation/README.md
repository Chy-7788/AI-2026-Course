# 三系统统一评测

正式评测使用同一组 2,691 个有标签 question_id；results/selected_ids_2691.json 保存题目清单，metadata/experiment.json 保存原始评测配置、模型指纹及运行参数。保持固定的评测代码与输入指纹，以支持结果复现。

将原 task3_person1_handoff_2691.zip 解压出的 data/、results/ 与 traces/ 放入对应位置。模型推理还需相应外部基座和 adapter；SFT 使用原始基座与 SFT LoRA，PPO 使用合并 SFT 权重的基座与 PPO LoRA。

    python -m pip install -r requirements-analysis.txt
    python code/export_results.py --output analysis/exported
    python code/compute_metrics.py --output analysis/recomputed
    python code/inspect_case.py --id train_65124

推理环境安装 CUDA 版 PyTorch 和 requirements-inference.txt，运行 python code/run_evaluation.py --help 查看固定参数、模型路径及新输出目录设置。

主 Accuracy 采用 relaxed_substring_yesno_v1；严格 EM 比较归一化后的预测和参考答案；修正次数、停止原因与组合耗时分别记录。
