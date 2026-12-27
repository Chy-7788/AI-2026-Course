
# 模型权重与资源获取

## 1. 预训练模型

本项目使用Stable Diffusion 2、LivePortrait及相关人脸处理模型。

预训练模型的来源、文件路径、大小及SHA256校验信息见
[预训练模型配置](../configs/pretrained_assets.json)。

为控制课程仓库的文件规模，本目录仅保留权重来源及校验信息。

## 2. 微调模型权重

本项目训练得到的FiLM与LoRA增量权重约为5.22 MB，
包含1,280,512个可训练参数。

增量权重及相关运行文件可从以下项目仓库获取：

[Face-Anonymization-Group15](https://github.com/Chris-F-Lewis/Face-Anonymization-Group15)

请将其中的outputs目录复制到本组项目根目录下，
保持原有的文件结构及相对路径。

## 3. 权重检查与恢复

在本组项目根目录下执行以下命令，检查预训练模型文件。

    python scripts/restore_pretrained_assets.py

自动下载配置中具有可用下载地址的模型文件。

    python scripts/restore_pretrained_assets.py --download

如已有完整的模型运行环境，可使用以下命令恢复模型文件。

    python scripts/restore_pretrained_assets.py --source-dir /path/to/runtime

FaceNet模型的来源及下载信息见
[facenet_source.json](facenet_source.json)。
