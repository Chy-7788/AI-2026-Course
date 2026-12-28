# Agent 第 02 组 · Paper Agent 论文检索与研究报告智能体

输入一个研究问题，Paper Agent 将多源检索结果去重、排序，选择相关论文，提取可用全文，生成逐篇笔记和带参考文献的综合报告。桌面端可回看筛选理由、原文、处理进度和失败记录。

[项目源码](code/) · [离线示例报告](results/demo-report.md) · [五步工具调用记录](results/demo-run.json) · [真实模型对照实验](results/experiments.md)

## 运行结果

本次演示使用默认问题“如何利用长期记忆与历史经验复用，减少 LLM Agent 在多步骤任务中的 Token 消耗，同时保持任务成功率？”

| 工具 | 本次输出 |
| --- | --- |
| `search_papers` | arXiv 和 OpenAlex 各 12 条合成记录，合并去重后 18 篇 |
| `select_top_k_papers` | 选中 `demo:001` 至 `demo:005` |
| `prepare_fulltexts` | 5 份可读正文，保留页码标记。[第一篇转换结果](results/demo-text.md) |
| `summarize_selected_papers` | 5 份标记为 `demo_fixture` 的笔记。[第一篇笔记](results/demo-note.md) |
| `generate_research_report` | [综合报告](results/demo-report.md)包含 5 条示例引用，最终状态为 `demo_completed` |

离线演示走真实的 MCP 客户端和服务端，控制流程、论文和模型回复均使用预设样例。外部请求与错误均为 0。命令行显示 `demo smoke=True`、`complete success=False`，因为完整成功指标只统计真实研究，样例笔记也不计入真实全文总结。

在[项目历史实验](results/experiments.md)中，对相同五份论文笔记做三次配对比较，旧版报告三次均在输出上限处截断，结构化版三次均通过格式及引用校验。该实验只测报告生成阶段，事实准确性仍需对照原文检查。

## 快速复现

仅运行命令行需要 Python 3.11 或更高版本，推荐 Python 3.12。首次安装需要联网，离线演示无需密钥、GPU 或模型权重。以下命令从课程仓库根目录执行。

**Linux / macOS**

```bash
cd Agent/group-02/code
python3 -m venv .venv-v2
source .venv-v2/bin/activate
python -m pip install -e .
python -X utf8 -m paper_agent.cli --mode demo --k 5
```

**Windows PowerShell**

```powershell
cd Agent\group-02\code
py -3.12 -m venv .venv-v2
.\.venv-v2\Scripts\python.exe -m pip install -e .
.\.venv-v2\Scripts\python.exe -X utf8 -m paper_agent.cli --mode demo --k 5
```

终端末尾的 `Run output` 指向 `code/data/runs/<run_id>/`。打开 `reports/` 查看综合报告，`markdown/` 和 `summaries/` 保存原文和单篇笔记。完整结果和事件分别在 `run.json`、`trace.jsonl`。每次运行的编号、路径和耗时会变化。

### 桌面界面

完成 Python 安装后，在同一个 `code/` 目录下使用 Node.js 22+ 和 npm 执行以下命令。Electron 需要图形桌面，开发模式会自动查找上面创建的 `.venv-v2`。

```sh
npm ci
npm run build
npm start
```

在研究页输入问题，选择论文数量和是否并行。可在设置中切换论文来源、排序、全文转换、单篇分析和报告方法。桌面端默认选择 3 篇，复现上面的规模时请选择 5 篇。

下图来自独立的桌面离线测试。该任务选择 1 篇样例论文，左侧为会话记录，中间显示 MCP 工具执行过程，右侧为可导出的综合报告。

![Paper Agent 桌面端展示检索、筛选与报告](results/desktop.png)

### 真实检索与分析

在 `code/` 下按 [环境变量示例](code/.env.example) 配置本地 `.env`，填写 `DEEPSEEK_API_KEY`，按需设置 `OPENALEX_API_KEY`。示例文件默认启用 live 模式，真实请求可能产生费用。请勿提交密钥、用户配置和研究历史。下面的命令使用已激活的 Python 虚拟环境，Windows 也可将 `python` 替换为 `.\.venv-v2\Scripts\python.exe`。

```sh
python -X utf8 -m paper_agent.cli "长期记忆如何降低 Agent 的推理成本？" --mode live --k 3 --execution-mode concurrent
```

可用 `--execution-mode sequential` 顺序执行。语义排序与联合重排需要额外安装 `python -m pip install -e ".[semantic]"` 并准备相应模型缓存。请根据实际排序记录判断是否回退。下载、解析或模型校验失败时，检查运行记录中的错误与材料范围，部分结果可能仅含初步笔记。

## 实现与测试

- [MainAgent](code/src/paper_agent/main_agent.py) 通过官方 MCP v2 客户端调用[服务端工具](code/src/paper_agent/server.py)。[处理流程](code/src/paper_agent/services/pipeline.py)协调 arXiv、OpenAlex 和可选的 Crossref 题录，处理重复候选、全文缺失和候补论文。
- [任务智能体](code/src/paper_agent/agents/)负责论文筛选、分析和综合。结构化报告由模型生成比较和引用字段，程序核对论文标识、覆盖范围并排版。格式错误或截断时最多再生成一次。
- [React 界面](code/frontend/src/)通过 [Electron](code/electron/) 与本地 Python 服务通信。命令行与桌面端共用研究流程。

在 `code/` 下激活虚拟环境并安装开发依赖后，可运行离线检查。前端检查需要先完成上述 npm 安装和构建。

```sh
python -m pip install -e ".[dev]"
python -m ruff check src tests scripts
python -m pytest -q
npm run typecheck
npm run test:frontend
npm run test:electron
npm run test:e2e
```

在有图形桌面的环境中可运行 `npm run test:e2e`。建议使用 1920 × 1080 屏幕启动，测试会主动切换为紧凑布局。本次在 Linux、Python 3.12 和 Node.js 24 下复测，Python 测试通过 576 项，跳过 3 项需联网的测试。Ruff、类型检查、构建、前端与 Electron 单元测试通过，[桌面端 25 项离线检查](results/desktop-checks.json)全部通过。

提交源码取自[项目主分支快照 de1192d](https://github.com/xuexia004/assignment/tree/de1192d564bd357e0fb53e5d88b9a9be88ef374c)。课程版保留运行代码、配置、测试、脚本和精选结果，省略开发日志、构建产物与本地数据。
