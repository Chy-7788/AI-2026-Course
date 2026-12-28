# 第 6 组｜具有批判修正能力的 RAG 系统

在 2WikiMultiHopQA 多跳问答中，系统先检索证据，由 Qwen2.5-7B-Instruct 生成短答案。Llama-3.1-8B-Instruct 根据证据决定停止或要求修正。训练时冻结回答模型，用 GRPO 优化批判器的 LoRA 参数。我们关注两个问题：批判器能纠正多少错误，又会改错多少原本正确的答案？

## 技术报告与演示

- [技术报告（PDF，9 页）](material/report.pdf)介绍检索方法、批判器训练和对照实验。
- [系统演示（MP4，约 1 分 46 秒）](material/demo.mp4)展示问答与批判修正过程。若 GitHub 无法在线播放，请点击 Download raw file 下载观看。
- [实验结果](#系统效果与实验结果)汇总两代批判器的准确率、纠错与误改情况。

## 快速体验

从本文件所在的 group-06 目录开始。使用 Python 3.11 或 3.12，以下命令适用于 macOS 和 Linux。两个演示都使用脚本化模型，无需联网、GPU 或真实数据。

```bash
cd code
python3.12 -m venv .venv
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
(cd critic-grpo && python -m ragcritic demo --example)
python -m raglab smoke --output outputs/demo
python -m raglab demo --run-dir outputs/demo/critique
```

使用 Python 3.11 时将首条 Python 命令改为 python3.11。在浏览器打开 http://127.0.0.1:8765 查看检索文档、初答和修正过程，按 Ctrl+C 结束。再次运行请更换输出目录，并同步修改回放路径。

- 独立示例中，Mira Vale 出生于 Northport，现居 Eastbay。初答误选居住地，第一轮改为 Northport，第二轮返回 `critic_stop`。
- 主程序分别运行 vanilla、critique 和 rl 三种模式。每种模式在 `outputs/demo/<模式>/` 下保存逐题记录 `traces.jsonl` 和指标 `metrics.json`。这 3 道虚构题仅用于检查流程，rl 模式在此处不更新参数。
- 如需安装命令行工具，在 code 下运行 `python -m pip install -e .`。核心测试命令为 `python -m unittest discover -s tests -v`。

## 系统效果与实验结果

**检索升级带来了最大的提升。** 在 512 道多跳问答题上，混合检索与多跳证据构建将普通 RAG 的归一化精确匹配率（EM）从 42.97% 提高到 59.96%。在此基础上，第一代批判器 pilot-12 又净增 11 道正确答案，最终达到 **62.11%**。

以汇报中的问题“Liliana Lubińska 的丈夫死于何处？”为例，初答 Mediterranean Sea 把死亡地点关联到了错误的人物。要回答这道题，系统需要先确认她的丈夫是 Jerzy Konorski，再查他的死亡地点，得到 **Warsaw（华沙）**。批判器负责指出需要核查的关系，回答模型据此补查证据。只有新答案通过核验，系统才会替换初答。

以下数据来自第 6 组课程汇报《具有批判修正能力的 RAG 系统》第 13–18 页及[批判器实验报告](code/critic-grpo/README.md)。纠错指把错误初答改对，误改指把正确初答改错。平均修正次数统计每题发起的修正请求，包括最终被拒绝的候选。

### 1. 批判器能带来多少净收益？

历史主评测采用在线百科检索。除旧版基线外，下表各方法共享新版 RAG 的初答。

| 方法 | 答对题数 | EM | 纠错 | 误改 | 平均修正次数 |
|---|---:|---:|---:|---:|---:|
| 旧版普通 RAG | 220/512 | 42.97% | — | — | — |
| 新版普通 RAG | 307/512 | 59.96% | 0 | 0 | 0.000 |
| 未训练的 Llama 批判器 | 310/512 | 60.55% | 10 | 7 | 0.291 |
| **pilot-12（单轮 GRPO）** | **318/512** | **62.11%** | **12** | **1** | 0.254 |
| 引入 GLM 外部打分的强化学习方案 | 308/512 | 60.16% | 12 | 11 | 0.529 |

pilot-12 与 GLM 打分方案都纠正了 12 题，但后者同时改错了 11 题，最终仅净增 1 题。pilot-12 相对新版普通 RAG 提高 **2.15 个百分点**，汇报给出的 95% 区间为 +0.98 至 +3.52 个百分点。平均耗时由 7.64 秒/题增至 10.96 秒/题。

### 2. 为什么要核验修正候选？

在 256 题奖励消融实验中，移除门控后，系统纠正了 5 题，却改错了 9 题，EM 比本组普通 RAG 低 1.56 个百分点。这个结果说明，只统计纠错数会高估修正的收益。

| 消融方案 | EM | 纠错 | 误改 |
|---|---:|---:|---:|
| 普通 RAG | 55.47% | 0 | 0 |
| 未训练批判器 | 57.03% | 4 | 0 |
| pilot-12 | 57.03% | 4 | 0 |
| 叠加辅助奖励 | 56.64% | 5 | 2 |
| 移除门控约束 | 53.91% | 5 | 9 |
| 完整有界奖励 | 55.47% | 5 | 5 |

### 3. 两代批判器在统一离线环境下表现如何？

第二阶段从 pilot-12 继续训练。128 题调优集上，第 1,280、1,536、1,792 和 2,048 组的 EM 均为 56.25%，且均无误改。其中第 1,280 组平均每题仅发起 0.047 次修正，次数最少，因此选为 offline-1280。

随后在独立的 256 题确认集上，统一使用 DBpedia 离线快照和日期核验。此轮普通 RAG 的基线与上面的消融实验不同，结果应在各表内部比较。

| 方法 | 答对题数 | EM | 纠错 | 误改 | 平均修正次数 |
|---|---:|---:|---:|---:|---:|
| 普通 RAG | 144/256 | 56.25% | 0 | 0 | 0.000 |
| **pilot-12** | **148/256** | **57.81%** | **4** | 0 | 0.234 |
| offline-1280 | 145/256 | 56.64% | 1 | 0 | 0.098 |

两代模型在这批题上都没有误改。offline-1280 将修正请求从 60 次降至 25 次，但也少纠正了 3 题。**pilot-12 的准确率最高，offline-1280 发起的修正更少。** 分题型看，是非与比较题准确率超过 92%，实体关系题不足 40%。同名实体消歧和跨文档关系匹配仍是主要难点。

### 4. 正式盲测与结果范围

课程汇报记录了四台服务器、十张 GPU 完成的 **12,576 题**盲测。普通 RAG、pilot-12 和 offline-1280 分别导出 `rag.csv`、`pilot12.csv` 和 `offline1280.csv`。每份文件均通过行数、ID 顺序、答案非空和轨迹一致性检查，触发格式修补或重新作答的比例均低于 0.7%。

盲测没有公开标签，上述 EM 均为历史验证结果。实验使用单个随机种子，确认集规模有限，零误改仅适用于该次评测。提交包不含历史在线服务、模型权重、百科索引或预测文件，快速体验中的虚构样例仅用于验证流程。

## 真实模型运行

以下两套实现依赖版本不同，请在独立环境运行。课程数据、模型和工作目录均由运行者在本地准备。每次训练或评估使用新的输出目录。

### 批判器配对实验

在支持 BF16 的 Linux CUDA 服务器上，从 group-06 进入 [critic-grpo](code/critic-grpo/)。将课程压缩包放在 /path/to/course.zip 对应的实际位置，包根目录应有 train.json、test.json 和 sample_submission.csv。将上述两个模型的 Hugging Face 权重分别放在 models/qwen 和 models/llama。以下命令关闭可选重排，若已在 models/reranker 准备好重排模型，可省略 --no-reranker。

```bash
cd code/critic-grpo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,test]'
python -m pytest -q
python -m ragcritic prepare /path/to/course.zip
python -m ragcritic train --steps 16 --output runs/pilot --no-reranker
python -m ragcritic evaluate --mode compare --split confirmation --adapter runs/pilot/step-0012 --output runs/paired --no-reranker
```

训练产生参数更新后才会保存检查点。若未生成 step-0012，请检查 progress.jsonl，并将命令中的路径换为实际保存的检查点。查看 `runs/paired/metrics.json` 和同目录逐题 JSONL。若需继续两轮训练，运行 `python -m ragcritic train --init runs/pilot/step-0012 --steps 2048 --output runs/trajectory --no-reranker`。可用 `python -m ragcritic dbpedia` 另建离线索引，并通过 --dbpedia 指定 facts.sqlite。

### AutoDL 训练与预测

建议使用单卡显存至少 48 GB 的 Linux CUDA 环境。按[配置](code/autodl/configs/autodl.json)设置模型、数据和输出路径，数据目录包含 train.json、test.json、demos.json 和 sample_submission.csv。从 group-06 执行：

```bash
cd code/autodl
bash run_all.sh --skip-predict
```

去掉 --skip-predict 可继续全量预测并导出 CSV。启动日志默认保存到 code/autodl/.cache/run-all/，评估和预测文件写入配置中的 work_dir。详见[服务器运行说明](code/autodl/README.md)。核心框架的[架构](code/docs/architecture.md)、[训练方法](code/docs/training.md)与[实验规范](code/docs/experiments.md)另列于 code/docs。
