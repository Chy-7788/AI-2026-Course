# 第 01 组 · 基于 MCP 的多源论文检索与总结智能体

输入一个研究想法，主智能体通过 MCP 调用 `search_papers` 检索 arXiv 和 OpenAlex。服务端合并、去重并排序候选论文，再通过 `build_report` 让任务智能体选出 Top-K。系统读取可公开访问的 PDF，转换成 Markdown，生成逐篇总结与综合研究报告。

[网页演示](code/demo.png) · [单篇总结示例](results/example-summaries/staged-repeat-3/A1.md) · [真实环境实验](results/real-experiment-analysis/real_environment_benchmark_analysis.md) · [离线模拟实验](results/simulated/simulation-20261023-191217-953900/simulation_report.md)

## 安装

以下命令从本组目录 `Agent/group-01/` 开始。推荐使用 Linux 和 Python 3.11。使用网络模型时无需本地 GPU。

```bash
cd code
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 运行一次论文检索

在 `code/` 下首次执行 `cp -n .env.example .env`。使用支持工具调用的 OpenAI 兼容模型时，在本机 `.env` 中修改以下配置。模型服务的地址应填到 API 根路径，通常以 `/v1` 结尾。请替换尖括号中的内容，密钥仅保留在本机。

```dotenv
LLM_BACKEND=openai
LLM_BASE_URL=<服务地址>
LLM_MODEL=<模型名>
LLM_API_KEY=<个人密钥>
LLM_ALLOW_NO_KEY=0
PAPER_RANKING_METHOD=bm25
PDF_LAYOUT_MODE=legacy
PIPELINE_MODE=staged
```

```bash
python main_agent.py --idea "我想研究大语言模型的参数高效微调方法" --top-k 3 --concurrent
```

完整检索会访问论文网站并调用模型，可能消耗 API 额度。终端会显示 MCP 工具调用及结果路径。查看 `outputs/<run_id>/` 中的文件即可检查各阶段。

| 文件 | 内容 |
| --- | --- |
| `main_trace.json`、`selection.json` | MCP 调用记录、任务智能体的选择及理由 |
| `topk.json`、`summaries/`、`report.md` | Top-K 处理状态、逐篇总结、综合报告 |
| `metrics.json` | 各阶段运行时间、完成数量与成功标志 |

论文可能受限流或全文权限影响。检查 `task_success` 和 `completed_count` 可确认是否完成全部 3 篇。网页界面和本地模型的配置见[部署指南](code/README.md)。

![论文研究智能体网页界面](code/demo.png)

## 优化与实验

原流程最多同时处理两篇论文。优化后下载、转换、总结各自限制并发数，实验中分别设为 4、1、2。前一篇等待模型总结时，后续论文可以先下载和转换。

**真实环境。** 固定 10 篇论文，共运行 9 次，90 次论文处理成功 89 次，1 次因 PDF 下载连接失败而中断。下载和模型响应时间波动较大，未观察到稳定的端到端加速。[查看逐轮数据与图表](results/real-experiment-analysis/real_environment_benchmark_analysis.md)。

**离线模拟。** 用固定延迟模拟三个阶段，每种模式各运行 20 轮。下表为每批 10 篇论文的耗时中位数，反映受控条件下的调度差异。[查看完整模拟报告](results/simulated/simulation-20261023-191217-953900/simulation_report.md)。

| 模拟场景 | 整篇并发 | 分阶段并发 | 耗时缩短 |
| --- | ---: | ---: | ---: |
| 均衡 | 1.104 s | 0.768 s | 30.44% |
| API 耗时占主导 | 1.396 s | 1.176 s | 15.78% |
| 下载耗时占主导 | 1.063 s | 0.452 s | 57.46% |

安装依赖后，在 `code/` 中执行以下命令可离线检查三个场景，无需模型或密钥。将 `--repeats 1` 改为 `--repeats 20` 即可按报告轮数运行。结果保存在 `outputs/benchmarks/simulated/`。

```bash
python scripts/benchmark_pipeline_simulated.py --repeats 1
```

项目源码基于 [BUAA_Paper_Research_Agent 的 88a2d0f 版本](https://github.com/Verakinssd/BUAA_Paper_Research_Agent/tree/88a2d0fbff288b80dff968f2d9b4e05ed0655e3a)。扩展测试使用的冻结论文全文语料需单独获取，以上两种运行方式均不依赖该语料。
