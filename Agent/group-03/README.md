# Agent 第03组 · 多源论文检索与总结智能体

**小组成员** 李佳良、袁瑞清、马啸剑、张甜、洪永楠、马蕴芳、尚爱辰、陈寒、单诗尧、李娴静

输入研究主题后，智能体从 arXiv、Crossref、OpenAlex、Semantic Scholar、Europe PMC 和 OpenReview 检索论文。系统对候选论文去重、排序，下载并解析可获取的全文，生成单篇总结和综合报告。也可以直接输入 arXiv 编号，批量处理指定论文。

## 安装与运行

需要 Python 3.11 或以上。下列命令从 `Agent/group-03/` 目录执行，适用于 macOS 和 Linux。

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,processing]"
cp .env.example .env
python scripts/setup_env.py
python -m streamlit run src/paper_agent/ui/app.py
```

Windows PowerShell 使用 `python -m venv .venv` 创建环境，再用 `.venv\Scripts\Activate.ps1` 激活。模型密钥在本地 `code/.env` 中配置，详见[项目说明](code/README.md)。

## 使用示例

浏览器打开 <http://localhost:8501>，选择“完整研究流程”，输入研究主题，例如“5G/6G 移动边缘计算中的任务卸载策略”。完成后可在页面查看排序结果、单篇总结和综合报告，并下载 Markdown 文件。

选择“第三组独立演示”并输入 `1706.03762`，可直接处理指定论文。默认使用真实检索，需要网络连接。未配置模型密钥时，系统使用抽取式总结和模板报告。

## 运行结果

[演示视频](demo/demo.mp4) · [运行记录](code/docs/DEMO_RETRIEVAL_TEST_RESULTS.txt) · [完整流程验收记录](code/docs/QUALITY_ACCEPTANCE.md)

2026 年 11 月 7 日的界面测试中，一次 5G/6G 查询完成了九个阶段，返回 5 篇论文，其中 4 篇取得全文。部分来源触发了限流。该次测试未配置模型密钥，使用了抽取式总结和模板报告。
