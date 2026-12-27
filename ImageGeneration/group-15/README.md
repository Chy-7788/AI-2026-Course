# 保留表情与姿态的人脸匿名化

**Expression- and Pose-Preserving Face Anonymization**

《人工智能原理与应用》课程大作业

- 小组：第15组
- 任务类别：图像生成
- 项目仓库：https://github.com/Chris-F-Lewis/Face-Anonymization-Group15

## 1. 项目简介

本项目针对人脸匿名化任务，研究如何在改变输入人脸身份外观的同时，
保留原始人脸的面部表情、头部姿态及局部动作特征。

项目采用LivePortrait提取人脸运动信息，以Stable Diffusion 2为基础
生成模型，结合特征级线性调制（FiLM）与低秩适配（LoRA），实现
动作条件驱动的人脸生成。

通过教师样本构建、动作条件表示、局部区域加权监督及特征调制正则化
等多轮实验，逐步改善生成结果的动作保持能力与面部结构稳定性。

## 2. 方法介绍

### 2.1 整体框架

![整体框架](assets/framework.png)

输入人脸A提供表情与头部姿态信息，固定人脸B提供目标外观与上下文。

训练阶段，利用LivePortrait将输入动作迁移至固定人脸B，构建教师
图像X′，作为扩散模型微调的监督目标。

推理阶段，通过冻结的动作编码器提取输入人脸的动作条件，并将其
注入微调后的扩散生成模型，得到匿名化人脸X。

### 2.2 动作条件提取

采用LivePortrait提取21个三维动作控制点，将驱动控制点与固定参考
人脸的控制点作差，展开并标准化，得到63维动作条件向量。

$$
c=\frac{\operatorname{flatten}(K_{\mathrm{driving}}-K_B)-\mu}{\sigma}
$$

其中，$\mu$和$\sigma$分别为训练数据对应的均值与标准差。

### 2.3 FiLM与LoRA联合微调

采用FiLM（Feature-wise Linear Modulation）将动作条件映射为
特征通道的缩放系数与偏移系数，在生成网络的四个尺度上进行特征调制。

$$
h'=(1+\gamma)\odot h+\beta
$$

其中，$\gamma$和$\beta$由63维动作条件经过线性映射得到。

采用LoRA（Low-Rank Adaptation）对注意力层中的Q、K、V及输出
投影进行低秩微调，在冻结基础模型参数的情况下，提高生成模型对
动作条件的适应能力。

| 模块 | 可训练参数量 |
| ---- | -----------: |
| FiLM |      450,560 |
| LoRA |      829,952 |
| 合计 |    1,280,512 |

### 2.4 损失函数

训练目标由局部加权噪声预测损失、原始生成器预测约束及FiLM
系数正则项共同组成。

$$
\mathcal{L}=\mathcal{L}_{noise}
+0.1\mathcal{L}_{ref}
+0.01\mathcal{L}_{reg}
$$

- 局部加权噪声预测损失：提高眼部及嘴部区域的监督权重，
  改善局部动作的表达能力。
- 原始生成器预测约束：限制微调模型与原始生成器之间的预测偏差，
  保持预训练模型的生成能力。
- FiLM系数正则项：限制特征调制幅度，减少过度调制引起的面部畸变。

## 3. 环境配置

### 3.1 实验环境

| 项目         | 配置                          |
| ------------ | ----------------------------- |
| 操作系统     | Linux                         |
| Python       | 3.10.22                       |
| PyTorch      | 2.7.1+cu128                   |
| Torchvision  | 0.22.1+cu128                  |
| 基础生成模型 | Stable Diffusion 2 Inpainting |
| 动作编码器   | LivePortrait                  |

### 3.2 安装依赖

以下命令均在本组项目根目录下执行。

```bash
python3.10 -m venv .envs/face_diffusion
source .envs/face_diffusion/bin/activate

python -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128

python -m pip install --no-deps \
    -r requirements/face_diffusion_portable_requirements.txt

python -m pip install --no-deps \
    --target .envs/motion_teacher_deps \
    -r requirements/motion_teacher_deps_pip_freeze.txt
```

### 3.3 第三方代码及预训练模型

恢复第三方源代码并应用兼容性补丁：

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

第三方模型及源代码的具体来源见：

- [第三方资源说明](THIRD_PARTY.md)
- [预训练模型配置](configs/pretrained_assets.json)
- [上游代码配置](configs/upstream_sources.json)

课程提交目录不包含大型预训练模型、课程数据集及模型权重。

本项目训练得到的增量权重及配套运行文件可从以下独立项目仓库获取，
使用时需保持原有相对路径。

[项目代码及增量权重](https://github.com/Chris-F-Lewis/Face-Anonymization-Group15)

## 4. 模型训练

### 4.1 训练配置

| 参数           | 设置   |
| -------------- | ------ |
| 教师样本总数   | 66     |
| 最终训练配对数 | 8      |
| 参数更新次数   | 1024   |
| Batch Size     | 1      |
| 优化器         | AdamW  |
| FiLM学习率     | 0.001  |
| LoRA学习率     | 0.0001 |
| LoRA Rank      | 4      |
| LoRA Alpha     | 4      |
| 局部区域权重   | 4      |
| 训练精度       | FP32   |

### 4.2 训练入口

查看训练配置：

```bash
python scripts/show_071_config.py
```

检查训练入口及源码配置：

```bash
python -B -m course.clfa_direction_sft_v1.train8_film_regularized071
```

查看训练数据引用信息：

```bash
python scripts/check_training_inputs.py
```

检查训练数据完整性：

```bash
python scripts/check_training_inputs.py --data-root /path/to/artifacts
```

完整训练需要准备教师图像、潜变量、动作条件及区域监督数据。

详细训练流程见[训练说明](docs/TRAINING.md)。

## 5. 模型推理

## 5. 模型推理

本项目提供面向课程测试集的批量推理程序，支持人脸裁剪与对齐、
动作条件提取及扩散图像生成。

### 5.1 推理程序入口

主程序位于：

`course/clfa_direction_sft_v1/formal071/__main__.py`

各功能模块如下：

| 文件                                 | 功能                         |
| ------------------------------------ | ---------------------------- |
| formal071/__main__.py          | 批量推理主程序               |
| formal071/data.py                    | 测试数据读取及输入校验       |
| formal071/stages.py                  | 人脸裁剪、动作提取及扩散生成 |
| formal071_portable_crop.py           | 人脸裁剪与对齐               |
| scripts/assemble_formal071_images.py | 生成结果汇总                 |
| scripts/verify_course_submission.py  | 提交结果格式校验             |

### 5.2 运行方法

完成环境配置、预训练模型及增量权重准备后，在本组项目根目录下
执行以下命令，查看推理程序的运行参数：

```bash
python -m course.clfa_direction_sft_v1.formal071 --help
```

按照以下四个阶段依次执行批量推理：

| 执行阶段      | 功能                           |
| ------------- | ------------------------------ |
| freeze-inputs | 读取官方测试数据并建立输入清单 |
| crop          | 完成人脸裁剪与对齐             |
| extract-E     | 提取63维动作条件               |
| sample        | 执行46步扩散采样并保存生成图像 |

各阶段均通过主程序调用，并根据实际数据路径及配置指定输入、
输出目录、文件校验值和处理样本数量。

### 5.3 推理配置

| 参数           | 设置       |
| -------------- | ---------- |
| 动作条件维度   | 63         |
| 扩散采样步数   | 46         |
| 生成分辨率     | 512 × 512 |
| 正式测试样本数 | 2000       |

详细推理流程及环境配置见[推理说](docs/INFERENCE.md)

推理流程包括人脸裁剪与对齐、动作条件提取、条件扩散生成
以及输出图像保存。

| 参数           | 设置       |
| -------------- | ---------- |
| 动作条件维度   | 63         |
| 扩散采样步数   | 46         |
| 生成分辨率     | 512 × 512 |
| 正式测试样本数 | 2000       |

查看推理入口及可用参数：

```bash
python -B -m course.clfa_direction_sft_v1.formal071 --help
```

推理程序包含以下四个阶段：

| 阶段          | 功能                       |
| ------------- | -------------------------- |
| freeze-inputs | 读取课程数据并建立输入清单 |
| crop          | 人脸裁剪与对齐             |
| extract-E     | 提取63维动作条件           |
| sample        | 执行扩散采样并生成图像     |

正式推理入口使用课程提供的数据划分和文件映射。
运行前需恢复模型权重、固定外观条件及归一化参数。

详细配置见[推理说明](docs/INFERENCE.md)。

## 6. 实验结果

### 6.1 局部加权监督实验

![局部加权监督](assets/local_weighting.png)

通过提高嘴部及下半脸区域的监督权重，增强模型对局部动作的
学习能力，改善闭眼、张嘴等动作的表达效果，使嘴部形态更加接近教师目标。

### 6.2 FiLM正则化消融实验

![正则化对比](assets/regularization.png)

| 评价指标             |  无正则 |          加入正则 |
| -------------------- | ------: | ----------------: |
| FiLM系数平方统计     |  5.1246 |  **0.2254** |
| 开发集头姿误差（°） | 10.5638 | **10.5562** |

加入FiLM系数正则后，特征调制幅度明显降低，在保持头部姿态
控制能力的同时，有效缓解了面部褶皱和结构畸变问题。

### 6.3 训练样本生成结果

![训练结果](assets/training_results.png)

上图展示侧脸与露齿微笑两个训练样本的生成结果。
同一模型能够根据不同动作条件生成具有不同头部姿态和面部表情
的人脸图像，同时保持相对统一的目标外观。

### 6.4 新输入生成结果

![测试结果](assets/testing_results.png)

对于未参与梯度更新的新输入，模型仍能够根据提取的动作条件
调整生成图像的头部方向及嘴部形态。

### 6.5 定量评价

在2000张测试图像上进行生成与评价，其中以下三项指标具有
1918组共同有效配对。

| 评价指标          | 原始生成器 |           最终模型 | 相对改善 |
| ----------------- | ---------: | -----------------: | -------: |
| 头姿误差（°）↓  |    16.0955 |  **13.3944** |    16.8% |
| 嘴部MSE ↓        |   0.026956 | **0.020083** |    25.5% |
| 表情余弦相似度 ↑ |     0.5204 |   **0.6275** |    20.6% |

### 6.6 改善样本覆盖情况

| 评价指标       | 改善样本数 | 改善比例 |
| -------------- | ---------: | -------: |
| 头姿误差       |       1487 |    77.5% |
| 嘴部MSE        |       1180 |    61.5% |
| 表情余弦相似度 |       1236 |    64.4% |

完整评价结果见[实验指标汇总](docs/FORMAL_METRICS.md)。

## 7. 项目目录

```text
group-15/
├── assets/          # 模型架构及实验结果图片
├── configs/         # 模型及实验配置
├── course/          # 核心模型、训练及推理代码
├── docs/            # 方法与实验说明
├── patches/         # 第三方代码兼容性补丁
├── requirements/    # 环境依赖
├── scripts/         # 环境准备及检查脚本
├── tools/           # 辅助工具
├── weights/         # 权重来源及校验信息
├── .gitignore
├── README.md
└── THIRD_PARTY.md
```

## 8. 参考项目与致谢

本项目基于以下开源方法及预训练模型开展研究：

- Stable Diffusion 2
- LivePortrait
- Feature-wise Linear Modulation (FiLM)
- Low-Rank Adaptation (LoRA)

第三方代码、模型来源及版本信息详见
[THIRD_PARTY.md](THIRD_PARTY.md)。
