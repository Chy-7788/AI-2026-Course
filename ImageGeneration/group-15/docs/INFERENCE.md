
# 模型推理说明

## 1. 推理流程

本项目采用分阶段批量推理方式，对课程提供的2000张测试图像
进行人脸匿名化处理。

推理过程中，首先对输入人脸进行裁剪与对齐，随后利用冻结的
LivePortrait动作编码器提取63维动作条件，结合固定参考人脸
的外观特征，通过经过FiLM与LoRA微调的扩散生成模型完成
匿名化人脸生成。

### 1.1 推理程序入口

主程序位于：

`course/clfa_direction_sft_v1/formal071/__main__.py`

相关功能模块如下：

| 文件                                 | 功能                             |
| ------------------------------------ | -------------------------------- |
| formal071/__main__.py          | 推理主程序及命令行参数解析       |
| formal071/data.py                    | 数据读取、输入清单构建与文件校验 |
| formal071/stages.py                  | 人脸裁剪、动作提取及扩散生成     |
| formal071_portable_crop.py           | 人脸裁剪与对齐                   |
| scripts/assemble_formal071_images.py | 批量生成结果汇总                 |
| scripts/verify_course_submission.py  | 提交文件格式校验                 |

### 1.2 推理参数

| 参数           | 设置         |
| -------------- | ------------ |
| 测试样本数量   | 2000         |
| 原始图像分辨率 | 1024 × 1024 |
| 动作控制点数量 | 21           |
| 动作条件维度   | 63           |
| 扩散采样步数   | 46           |
| 生成图像分辨率 | 512 × 512   |
| 随机种子       | 0            |

## 2. 运行环境

原始实验环境如下：

| 项目        | 配置         |
| ----------- | ------------ |
| 操作系统    | Linux        |
| Python      | 3.10.22      |
| PyTorch     | 2.7.1+cu128  |
| Torchvision | 0.22.1+cu128 |

环境安装及第三方依赖配置见
[项目说明](../README.md)。

以下命令均在本组项目根目录下执行。

激活Python虚拟环境：

```bash
source .envs/face_diffusion/bin/activate
```

配置动作编码器依赖路径：

```bash
export PYTHONPATH="$PWD/.envs/motion_teacher_deps:${PYTHONPATH:-}"
```

配置GPU运行环境：

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 3. 模型与数据准备

### 3.1 预训练模型

推理所需的预训练模型主要包括：

- Stable Diffusion 2 Inpainting基础生成模型；
- LivePortrait动作提取模型；
- 人脸检测、裁剪与对齐模型。

恢复第三方源代码：

```bash
python scripts/restore_upstream.py --execute
```

检查预训练模型文件：

```bash
python scripts/restore_pretrained_assets.py
```

下载配置中具有可用下载地址的预训练模型：

```bash
python scripts/restore_pretrained_assets.py --download
```

具体模型来源及文件路径见
[预训练模型配置](../configs/pretrained_assets.json)。

### 3.2 微调模型及配套文件

本项目采用FiLM与LoRA联合微调，训练得到的增量权重约为
5.22 MB。

推理所需的增量权重、归一化参数、固定参考人脸模板及相关
运行记录可从以下项目仓库获取：

[Face-Anonymization-Group15](https://github.com/Chris-F-Lewis/Face-Anonymization-Group15)

下载后，将原项目中的outputs目录复制到本组项目根目录下，
保持原有文件结构及相对路径。

主要运行文件如下：

| 文件                 | 功能                   |
| -------------------- | ---------------------- |
| final.pt             | FiLM与LoRA增量权重     |
| final.pt.json        | 模型权重元数据         |
| normalization.npz    | 动作条件标准化参数     |
| B_template.npz       | 固定参考人脸控制点模板 |
| conditioning.pt      | 固定参考人脸条件特征   |
| plan.json            | 模型训练及配套资源配置 |
| terminal_report.json | 模型训练终态记录       |

### 3.3 测试数据

使用课程提供的原始数据集及数据划分文件。

建议按照以下目录结构组织数据：

```text
data/
├── metadata/
│   ├── README.md
│   ├── test.csv
│   ├── train.csv
│   ├── val.csv
│   └── make_submission.py
└── dataset/
    └── images/
        └── ...
```

其中，test.csv记录测试图像的样本编号及相对路径。
图像路径应与CSV中的image_path字段保持一致。

正式推理程序会检查原始测试清单、样本数量、数据划分、
图像格式及模型文件完整性。请保留课程提供的原始CSV文件，
避免重新保存或修改文件内容。

## 4. 批量推理方法

### 4.1 查看程序参数

```bash
python -B -m course.clfa_direction_sft_v1.formal071 --help
```

主程序支持以下四个执行阶段：

| 阶段          | 功能             |
| ------------- | ---------------- |
| freeze-inputs | 建立测试数据清单 |
| crop          | 人脸裁剪与对齐   |
| extract-E     | 提取动作条件     |
| sample        | 执行扩散采样     |

各阶段独立执行，后续阶段读取前一阶段的输出结果。

### 4.2 获取源码校验值

运行以下命令查看当前推理程序的源码信息：

```bash
python -B -m course.clfa_direction_sft_v1.formal071 --source-info
```

可通过以下命令将源码校验值保存至环境变量：

```bash
SOURCE_SHA=$(python -B -m course.clfa_direction_sft_v1.formal071 \
    --source-info | python -c 'import sys,json; print(json.load(sys.stdin)["sha256"])')
```

### 4.3 建立测试数据清单

读取课程提供的测试数据及其文件映射关系，建立统一的输入清单。

```bash
python -B -m course.clfa_direction_sft_v1.formal071 freeze-inputs \
    --source-digest "$SOURCE_SHA" \
    --metadata-dir data/metadata \
    --dataset-root data/dataset \
    --out outputs/inference/manifest.json
```

计算输入清单的SHA256校验值：

```bash
MANIFEST_SHA=$(sha256sum outputs/inference/manifest.json | cut -d ' ' -f1)
```

### 4.4 人脸裁剪与对齐

使用CPU完成人脸检测、裁剪与对齐，生成后续动作编码所需的
标准化人脸图像。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m course.clfa_direction_sft_v1.formal071 crop \
    --source-digest "$SOURCE_SHA" \
    --manifest outputs/inference/manifest.json \
    --manifest-sha "$MANIFEST_SHA" \
    --start 0 \
    --count 2000 \
    --out outputs/inference/crop
```

### 4.5 动作条件提取

利用冻结的LivePortrait动作编码器提取人脸动作信息，
构建标准化的63维动作条件向量。

```bash
python -B -m course.clfa_direction_sft_v1.formal071 extract-E \
    --source-digest "$SOURCE_SHA" \
    --manifest outputs/inference/manifest.json \
    --manifest-sha "$MANIFEST_SHA" \
    --upstream outputs/inference/crop \
    --start 0 \
    --count 2000 \
    --out outputs/inference/motion
```

### 4.6 扩散模型生成

加载微调后的生成模型，根据动作条件执行46步扩散采样，
生成匿名化人脸图像。

```bash
python -B -m course.clfa_direction_sft_v1.formal071 sample \
    --source-digest "$SOURCE_SHA" \
    --manifest outputs/inference/manifest.json \
    --manifest-sha "$MANIFEST_SHA" \
    --upstream outputs/inference/motion \
    --arm 071 \
    --start 0 \
    --count 2000 \
    --out outputs/inference/generated
```

生成图像保存至：

```text
outputs/inference/generated/native/
```

如需生成原始基线模型的对照结果，可将参数`--arm 071`
修改为`--arm G0`，并指定独立的输出目录。

## 5. 命令行参数说明

| 参数            | 含义                                      |
| --------------- | ----------------------------------------- |
| --source-info   | 显示推理程序源码及校验信息                |
| --source-digest | 推理程序源码SHA256校验值                  |
| --metadata-dir  | 课程数据划分及元数据目录                  |
| --dataset-root  | 原始图像数据集根目录                      |
| --manifest      | 输入数据清单路径                          |
| --manifest-sha  | 输入数据清单SHA256校验值                  |
| --upstream      | 上一阶段的输出目录                        |
| --start         | 起始样本索引，从0开始                     |
| --count         | 当前处理的样本数量                        |
| --arm           | 生成模型选择，G0为基线模型，071为最终模型 |
| --out           | 当前阶段的输出路径                        |
| --resume        | 在原有配置一致的情况下恢复执行            |

首次运行时，各阶段应指定新的输出路径。

如需进行小规模测试，可在建立完整输入清单后，将裁剪、
动作提取及扩散生成三个阶段的`--count`统一设置为较小的数值。

## 6. 结果汇总与验证

批量生成完成后，可使用以下脚本进行结果整理与提交格式检查。

| 脚本                                 | 功能                   |
| ------------------------------------ | ---------------------- |
| scripts/assemble_formal071_images.py | 汇总生成图像           |
| scripts/verify_course_submission.py  | 检查提交文件及图像格式 |

具体运行参数可通过以下命令查看：

```bash
python scripts/assemble_formal071_images.py --help
python scripts/verify_course_submission.py --help
```

实验结果及定量评价见：

- [项目实验结果](../README.md#6-实验结果)
- [完整评价指标](FORMAL_METRICS.md)
