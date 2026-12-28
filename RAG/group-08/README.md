# 第 8 组 · 基于批判反馈与强化学习的检索增强问答改进

在课程版 2WikiMultiHopQA 上，我们固定回答模型 Qwen2.5-7B-Instruct 和每题的前 5 篇预检索文档，比较直接回答、原版批判器、监督微调批判器和继续经过 GRPO 训练的批判器。后三组共用同一份初始回答，由批判器给出反馈，再由 Qwen 修订一次并输出完整答案。

[课程报告 PDF](materials/课程报告.pdf) · [课程报告 Word](materials/课程报告.docx) · [汇报 PPT（末页含演示视频）](materials/PPT.pptx) · [完整运行指南](code/README.md) · [原项目仓库](https://github.com/Owensyr/rag-critic-grpo-course)

## 实验结果

| 实验组 | 批判器 | Kaggle 得分 | 较上一组提高（百分点） |
| --- | --- | ---: | ---: |
| Qwen 基线 | 无 | 0.45507 | — |
| Frozen CLM | 原版 LLaMA-3.1-8B-Instruct | 0.46382 | 0.875 |
| SFT CLM | 用 10,000 条批判样本监督微调的 CLM8B | 0.51311 | 4.929 |
| SFT CLM + GRPO | CLM8B 加载第 16 轮的 RL LoRA | **0.51523** | 0.212 |

每组提交 12,576 条完整回答。最大相邻增益出现在监督微调阶段。GRPO 在 SFT 基础上再提高 0.212 个百分点。实验仅运行一次，且两组推理引擎配置有差异，尚不能判断这一增益是否稳定。汇报第 16 页展示了当时的 Kaggle 公开榜截图。

训练曲线和四组得分对比见[课程报告](materials/课程报告.pdf)图 3 和图 5。下载 [PPT](materials/PPT.pptx) 后，可在放映模式下播放末页的系统演示。

## 运行方法

代码取自课程报告附录 A 对应的[项目版本 52bcabd](https://github.com/Owensyr/rag-critic-grpo-course/tree/52bcabd54e9738b2fbc641517d10912d5a499375)。从课程仓库根目录进入本组代码目录，后续命令均在此目录执行。已取得本目录的读者可跳过完整运行指南中的克隆步骤。

### 本地检查

使用 Python 3.10 或 3.11 即可检查文件、运行单元测试并预览评测命令，无需 GPU、模型权重或课程数据。

```bash
cd RAG/group-08/code
python3 tools/check_release.py --verify-manifest
python3 -m unittest discover -s tests -v
python3 tools/evaluate.py --config configs/paths.example.json --group rl --mode smoke --output runs/rl_smoke --dry-run
```

### GPU 训练与评测

历史环境为 Linux、Python 3.10 和 4 张 RTX 3090（每张 24 GB）。安装脚本分别创建推理和训练环境，依赖版本见 [requirements](code/requirements/)。

```bash
bash tools/setup_envs.sh
cp configs/paths.example.json configs/paths.json
export INFER_PY="$HOME/.venvs/rag-inference/bin/python"
export TRAIN_PY="$HOME/.venvs/clm-training/bin/python"
```

按[完整运行指南](code/README.md)第 2 至 6 节准备基础模型、作者预处理数据和课程提供的 `test.json`、`sample_submission.csv`，完成语料合成、SFT、权重合并及 GRPO。若仅运行基线，准备好 Qwen 7B 和课程评测输入即可。各组按以下顺序运行，后三组读取基线生成的初始回答。

```bash
python3 tools/evaluate.py --group qwen --mode full --output runs/qwen_full
python3 tools/evaluate.py --group frozen --mode full --output runs/frozen_full
python3 tools/evaluate.py --group sft --mode full --output runs/sft_full
python3 tools/evaluate.py --group rl --mode full --output runs/rl_full
```

每次运行使用新的输出目录。各组的 `runs/*_full/` 下保存运行清单和 `submission_*_full_rationale.csv`。CSV 的两列为 `id,answer`，其中 `answer` 为 Qwen 完整回答。模型权重和原始数据需从各自来源获取，详见[来源说明](code/THIRD_PARTY_NOTICES.md)。
