# 跨模态情感识别 · Gradio

从 EMO-LLM 目录启动，推荐 Python 3.12 独立环境。

~~~bash
python -m pip install -r demo/requirements-gradio.txt
python demo/app.py
~~~

打开 http://127.0.0.1:7860/ ，选择样例和输入协议，查看模型输出与标注对照。

## 样例回放

内置 13 个样例，每例均提供视频与文本、视频与音频两种协议的预测和标注。可按样本编号或文本搜索。未配置验证集时自动使用回放。设置 EMO_REPLAY=1 也可直接选择回放。配置课程视频后可同步查看原片。

## 实时推理

使用 Qwen2.5-Omni-3B 和 Combined SFT LoRA（checkpoint-1638）。先安装与 CUDA 匹配的 PyTorch 和 torchvision，再安装推理依赖。以下命令以 PowerShell 为例。

~~~powershell
python -m pip install "transformers>=4.52,<5" peft accelerate av soundfile numpy pillow imageio-ffmpeg librosa
$env:EMO_DATA_ROOT="D:\Dataset"
$env:EMO_ASSETS_ROOT="D:\demo_assets"
$env:EMO_REPLAY="0"
python demo/app.py
~~~

EMO_DATA_ROOT 对应包含 val.jsonl 与 videos/ 的课程验证集。EMO_ASSETS_ROOT 下的 base_3b/ 和 model_3b/ 分别存放基座与 LoRA，亦可按 [模型配置](model_options.json) 从 Hugging Face 加载。界面会标注结果来自实时推理或样例回放。模型输出保留在 JSON 区域，样例与模板提供冲突解释和澄清问题。
