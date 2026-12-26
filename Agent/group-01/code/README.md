# Paper Research Agent 部署指南

[第 01 组使用说明与实验结果](../README.md)包含命令行演示和离线并发实验。以下命令均在 `Agent/group-01/code/` 下执行，先按组内说明安装依赖并激活虚拟环境。

## 网页演示

首次启动时执行 `cp -n .env.example .env`，将 `PAPER_RANKING_METHOD` 设为 `bm25`，将 `PDF_LAYOUT_MODE` 设为 `legacy`。这套配置可以直接使用关键词排序和 PDF 文字提取。若需管理员功能，先执行 `python manage_users.py create-admin`，根据提示设置账号与密码。

```bash
python web_app.py --port 7860
```

打开 [本地工作台](http://127.0.0.1:7860)，注册并登录，进入“配置个人 API”。选择“网络 API”，填写兼容 OpenAI Chat Completions 且支持工具调用的服务地址、模型名和自己的密钥。点击“测试连接”并保存配置，返回工作台输入研究想法，开始检索。测试连接和研究任务都会向模型发出请求，可能产生费用。

网页账号的个人 API 配置保存在本机 `data/` 下。命令行独立读取 `.env`，不会复用网页账号的密钥。

![网页示例](demo.png)

## 可选的本地模型

使用本地模型时，需准备支持工具调用的 GGUF 权重和 llama.cpp 的 `llama-server`。请根据显存选择模型量化版本。在 `.env` 中设置以下值并替换两处绝对路径。

```dotenv
GGUF_MODEL_PATH=/absolute/path/to/model.gguf
LLAMA_SERVER_BIN=/absolute/path/to/llama-server
LLM_BACKEND=llamacpp
LLM_MODEL=qwen-local
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_API_KEY=
LLM_ALLOW_NO_KEY=1
PAPER_RANKING_METHOD=bm25
PIPELINE_MODE=staged
```

在第一个终端运行 `python deploy/serve_gguf.py`，保持服务运行。在第二个终端进入同一目录，激活环境后执行以下命令。

```bash
python check_local_model.py
python main_agent.py --idea "大语言模型的参数高效微调" --top-k 3 --concurrent
```

## 实验与测试

以下命令检查离线调度和报告生成，无需下载论文或配置模型。默认输出目录为 `outputs/benchmarks/simulated/`。

```bash
python -m unittest discover -s tests -p 'test_simulated_benchmarking.py'
python scripts/benchmark_pipeline_simulated.py --repeats 1
```

扩展的 100 条推理基准和语料完整性测试依赖项目原版的冻结语料。课程目录未打包论文全文。如需运行这些项目，可在本目录执行以下命令获取对应版本。

```bash
curl --location --fail --output benchmarks/corpus.tar.gz \
  https://raw.githubusercontent.com/Verakinssd/BUAA_Paper_Research_Agent/88a2d0fbff288b80dff968f2d9b4e05ed0655e3a/benchmarks/corpus.tar.gz
python -m benchmarks.prepare_corpus unpack
```

依赖历史分支或标签的扩展对比实验请在[原项目仓库](https://github.com/Verakinssd/BUAA_Paper_Research_Agent/tree/88a2d0fbff288b80dff968f2d9b4e05ed0655e3a)中运行。更多设置见[原项目部署文档](https://github.com/Verakinssd/BUAA_Paper_Research_Agent/blob/88a2d0fbff288b80dff968f2d9b4e05ed0655e3a/README.md)和[基准实验说明](benchmarks/EXPERIMENTS.md)。
