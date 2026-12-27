# 第 12 组 ｜ 多模态情感识别与跨模态冲突判别

**人工智能原理与应用 · 大模型后训练**

当画面中的表情与说出的话不一致时，模型能否分辨两种信号，并判断最终情感？我们比较了视频加文本（VT）和视频加音频（VA）两种输入。模型分别输出视觉情感、另一模态的情感、是否冲突及综合情感。

[基线实验](code/MM-LLMs-Emotion/docs/基线实验.md) · [实验结果总表](code/EMO-LLM/docs/01_实验结果总表.md) · [训练资料](code/EMO-LLM/README_下载说明.md)

## 主要结果

**7B SFT 在验证集上取得 0.947899 的综合分，7B GRPO 的情感 Macro-F1 达到 0.9571。** 我们在 666 条验证样本上比较了 SFT、GRPO、PPO 和 DAPO，并单独统计 74 条冲突样本的识别情况。

| 基座 | 方法与检查点 | 情感 Macro-F1 | 检出冲突 / 74 | 误报 / 592 | 验证综合分 |
|---|---|---:|---:|---:|---:|
| 3B | SFT（GRPO 第一轮起点） | 0.9403 | 57 | 51 | 0.922292 |
| 3B | GRPO 第一轮 · step 50 | 0.9510 | 58 | 51 | 0.928091 |
| 3B | PPO · attempt 100 | 0.9478 | 58 | 54 | 0.924108 |
| 7B | **SFT · epoch 2** | 0.9512 | 58 | 26 | **0.947899** |
| 7B | GRPO · step 200 | **0.9571** | 60 | 41 | 0.939911 |
| 7B | DAPO · score_focused · step 50 | 0.9508 | 60 | 40 | 0.937556 |

3B 模型经过第一轮 GRPO 训练后，情感 Macro-F1 从 0.9403 提升到 0.9510。7B 模型在第 2 轮 SFT 后准确识别了 58 条冲突样本和 566 条一致样本。综合分按情感 Macro-F1、冲突准确率和一致样本特异度分别加权 50%、30% 和 20% 计算。

[检查点明细](code/EMO-LLM/_audit/master_results.csv) · [SFT 逐轮对比](code/EMO-LLM/_audit/sft_epoch_curve.csv) · [实验分析](code/EMO-LLM/docs/02_关键发现.md)

![7B 训练过程中不同检查点的验证分数](code/EMO-LLM/docs/figures/fig02_7b_score_curves.png)

## 交互 Demo

[打开 Demo 说明](code/EMO-LLM/demo/README.md) · [查看源码](code/EMO-LLM/demo/app.py)

选择视频与文本（VT）或视频与音频（VA），即可对照模型预测与人工标注。下图选自内置样例，模型识别出画面与文字之间的情感冲突，四项判断均与标注一致。

![Demo 样例结果图：画面负向、文字正向，融合判断为正向](code/EMO-LLM/demo/example.svg)

## 项目结构

| 目录 | 内容 |
|---|---|
| [MM-LLMs-Emotion](code/MM-LLMs-Emotion/) | 视频采样、音频处理、零样本评测与指标计算 |
| [EMO-LLM](code/EMO-LLM/) | 多模态监督微调、三种强化学习算法、奖励函数与实验分析 |
| [demo](code/EMO-LLM/demo/) | Gradio 交互界面，支持 VT 和 VA 两种输入协议、模型与 LoRA 选择、预测与标注对照 |

## 基线与训练复现

1. **零样本评测**。从本组目录进入 [MM-LLMs-Emotion](code/MM-LLMs-Emotion/)，使用 Python 3.12 独立环境，安装与 CUDA 匹配的 PyTorch 和 torchvision。将课程数据放入 Dataset/，将对应模型放入 models/。以下示例只评测 Qwen3.5-2B 的 VT 输入。

   ~~~bash
   cd code/MM-LLMs-Emotion
   python -m pip install -r requirements-baseline.txt
   python scripts/baseline.py --model qwen35-2b --protocol VT --model-path models/qwen35-2b --output outputs/qwen35-2b
   ~~~

2. **监督微调**。在 Linux GPU 环境中进入 [7B SFT 与 GRPO](code/EMO-LLM/2026-10-30_23-00-Omni7B-SFT-GRPO/)。按[实验说明](code/EMO-LLM/2026-10-30_23-00-Omni7B-SFT-GRPO/策略、实现与运行说明.md)准备模型、标注、视频和训练样本池。先把 scripts/run_sft.sh 中的 PY、BASE、DATASETSRC、VIDEOSRC、POOLSRC 和缓存路径改成本机路径，再执行 bash scripts/run_sft.sh。
3. **强化学习**。按各实验目录内说明设置起始模型、奖励配置及数据路径，分别运行 [3B GRPO](code/EMO-LLM/2026-10-29_14-21-GRPO/)、[第二轮 GRPO](code/EMO-LLM/2026-10-29_23-22-GRPO/)、[PPO](code/EMO-LLM/2026-10-30_13-39-PPO/)、[7B GRPO](code/EMO-LLM/2026-10-30_23-00-Omni7B-SFT-GRPO/scripts/run_grpo.sh) 或 [DAPO](code/EMO-LLM/2026-11-01-DAPO/)。
4. **核对结果**。可直接查看[图表](code/EMO-LLM/docs/figures/)和汇总 CSV。[实验总表](code/EMO-LLM/docs/01_实验结果总表.md)列出了各轮训练的检查点与评测指标，便于对照不同训练策略的表现。

## 小组分工

| 姓名 | 承担任务 |
|---|---|
| 宋文烨 | 设计并进行实验、制作汇报幻灯片、项目汇报、文档制作 |
| 高悠然 | 设计并进行实验 |
| 吕昊轩 | 设计并进行实验、设计与制作系统演示 |
| 孙铭阳 | 制作汇报幻灯片 |
| 陈子睿 | 制作汇报幻灯片 |
| 轩士鑫 | 制作汇报幻灯片 |
| 仪志嘉 | 制作汇报幻灯片 |
| 刘鸣翔 | 文档制作 |
| 张慧泉 | 文档制作 |
| 杨柳 | 文档制作 |

## 代码来源与提交范围

本组将 [MM-LLMs-Emotion](https://github.com/gaoxiaomo/MM-LLMs-Emotion/tree/73e08fffa79ca821cfc304e758df2c4dc3418d41) 与 [EMO-LLM](https://github.com/wySong-code/EMO-LLM/tree/4494af1c857fd1d070c6ee908ed2732d5f1cf8b7) 整理到 code/ 下。[交互模块](https://github.com/wySong-code/EMO-LLM/pull/1)提供实时推理与样例回放。提交版包含代码、实验配置、指标明细与结果图表。模型权重和课程数据按[资源说明](code/EMO-LLM/README_下载说明.md)单独准备。
