# 模型训练说明

## 1. 训练入口

最终模型的训练程序位于：

`course/clfa_direction_sft_v1/train8_film_regularized071.py`

相关模块如下：

| 文件或目录                      | 功能                   |
| ------------------------------- | ---------------------- |
| configs/071.json                | 最终模型训练配置       |
| train8_film_regularized071.py   | 训练流程及FiLM正则化   |
| train66_region_sft025.py        | 区域加权监督及去噪训练 |
| motion_delta_film031/           | 动作条件处理与FiLM模块 |
| course/diffusion_sft_v1/lora.py | LoRA模块               |

## 2. 训练数据准备

采用LivePortrait构建66组教师样本，并从中选取8组配对样本
进行最终模型训练。

训练所需的数据包括：

- 教师图像及其潜空间表示；
- 63维标准化动作条件；
- 固定参考人脸的外观及上下文特征；
- 眼部、嘴部等局部区域的监督权重；
- 训练采样计划及噪声配置。

原始训练数据的文件引用及校验信息见
[训练输入配置](../configs/training_replay_inputs.json)。

## 3. 训练流程

1. 读取教师图像的潜空间表示及对应动作条件。
2. 根据训练时间步向潜变量添加噪声。
3. 使用原始生成器及微调生成器分别预测噪声。
4. 计算局部加权噪声预测损失、原始生成器预测约束及FiLM正则项。
5. 通过反向传播和AdamW优化器更新FiLM及LoRA参数。
6. 完成增量权重保存及重新加载检查。

训练过程中冻结动作编码器、基础UNet、VAE及文本编码器参数。

## 4. 配置及数据检查

查看训练配置：

```bash
python scripts/show_071_config.py
```

查看训练程序及参数配置：

```bash
python -B -m course.clfa_direction_sft_v1.train8_film_regularized071
```

查看训练输入文件引用数量：

```bash
python scripts/check_training_inputs.py
```

检查指定目录下的训练输入文件：

```bash
python scripts/check_training_inputs.py --data-root /path/to/artifacts
```

查看完整训练参数：

```bash
python -B -m course.clfa_direction_sft_v1.train8_film_regularized071 --help
```

## 5. 模型及数据说明

课程提交版本提供核心训练代码、模型配置及实验结果。

完整重现原始训练过程需要恢复对应的教师样本、潜空间缓存、
区域监督数据及训练计划。

已训练的增量权重及相关运行文件可从
[独立项目仓库](https://github.com/Chris-F-Lewis/Face-Anonymization-Group15)
获取

