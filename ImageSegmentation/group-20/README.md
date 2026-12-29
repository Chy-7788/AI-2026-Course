# 电子元器件 RGB-D 小目标实例分割

人工智能原理与应用（2026）课程大作业 · 第 20 组

## 项目简介

本项目使用对齐的 RGB 图像和 16 位深度图，对合成场景中的电子元器件进行单类实例分割，为每个 `component` 输出掩码和置信度。重点是找回可见区域小、相互遮挡或紧邻的元器件。

- **基线**使用 ResNet-50 和 Mask2Former，将 RGB 与归一化深度拼接为四通道输入。[基线配置](code/configs/baseline_rgbd.py)
- **改进版**单独编码相对深度、梯度和有效性信息，通过多尺度门控向 RGB 特征注入几何线索。训练增加小实例的局部与边界监督，推理按类别置信度与掩码质量筛选候选。[改进配置](code/configs/improved_rgbd.py) · [模型说明](code/docs/model_card.md)

## 环境与安装

| 组件 | 实验环境 |
| --- | --- |
| Python | 3.10.22 |
| PyTorch / torchvision | 2.1.0+cu121 / 0.16.0+cu121 |
| MMCV / MMEngine / MMDetection | 2.1.0 / 0.10.7 / 3.3.0 |
| GPU | NVIDIA GeForce RTX 4090，24 GB，CUDA 12.1 |

已有项目的 `seq` 环境可直接激活使用。新环境可从组目录进入 `code/` 后安装。MMCV 需要与 PyTorch 和 CUDA 匹配的编译算子。[环境安装文档](code/environment/INSTALL.md) · [精确版本记录](code/environment/versions.json)

```bash
cd code
conda create -n rgbd_submission python=3.10 -y
conda activate rgbd_submission
python -m pip install setuptools==69.5.1 numpy==1.26.4
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
python -m pip install -r requirements.txt
```

## 模型权重

北航云盘的 `weight/` 文件夹包含四份模型权重，分享期限为永久有效。[下载模型权重](https://bhpan.buaa.edu.cn/link/AA65F4158478764635AE54817FEA77D22E)

```
我把模型权重上传到
https://bhpan.buaa.edu.cn/link/AA65F4158478764635AE54817FEA77D22E
文件夹名：weight
有效期限：永久有效
```



在组目录下创建 `code/weights/`，将下载后的 `.pth` 文件按原文件名放到下表路径。表中路径均相对于 `ImageSegmentation/group-20/`。

| 权重文件 | 放置路径 | 用途 |
| --- | --- | --- |
| `baseline_init.pth` | `code/weights/baseline_init.pth` | 由 RGB 权重扩展得到，初始化四通道 RGB-D 基线的六轮训练。 |
| `baseline_rgbd.pth` | `code/weights/baseline_rgbd.pth` | 基线第 6 轮最佳权重，用于基线 Demo、验证、预测和测速。 |
| `improved_init.pth` | `code/weights/improved_init.pth` | 几何 RGB-D 阶段第 6 轮最佳权重，用于初始化改进版的最终六轮微调。 |
| `improved_rgbd.pth` | `code/weights/improved_rgbd.pth` | 最终改进阶段第 1 轮最佳权重，用于改进版 Demo、验证、预测和测速。 |

配对 Demo 需要两份 `*_rgbd.pth`。评估、预测或测速单个模型时，准备对应的 `*_rgbd.pth` 即可。重新训练时使用对应的 `*_init.pth`，完整包校验需要四份权重。[原始权重的 SHA-256 记录](results/provenance.json)

## 使用方法

以下命令均在组目录下的 `code/` 执行。预生成结果图可在下方直接查看，完整交互图集可用本地浏览器打开。[配对 Demo 图集](results/reports/visualizations/index.html)

### 重新运行样例 Demo

`code/examples/` 提供 12 张验证样例和 2 张测试样例。放好 `baseline_rgbd.pth` 和 `improved_rgbd.pth` 后，可用下列命令运行样例 `201983002`。按设备情况替换 `--gpu 0` 后的物理 GPU 编号，图集入口为 `code/outputs/demo/index.html`。

```bash
python demo/run_demo.py --data-root examples --sample-id 201983002 --gpu 0 --output outputs/demo
```

批量运行验证样例时去掉 `--sample-id 201983002`。自定义 RGB-D 输入的参数见 [Demo 使用说明](code/demo/README.md)。

### 校验权重与配置

安装依赖并放好全部四份权重后，在 `code/` 目录运行以下命令校验样例、权重、配置和文件哈希。

```bash
python tools/verify_package.py --check-configs
```

### 复核完整验证集

准备课程的完整 `data-seq/`，按所评估的模型放好对应的 `*_rgbd.pth`。把命令中的 `/path/to/data-seq` 换成数据集实际路径。[数据约定](code/docs/data_contract.md) · [权重用途、训练和测速命令](code/docs/reproducibility.md)

```bash
python tools/run.py evaluate --model baseline --data-root "/path/to/data-seq" --gpu 0 --work-dir outputs/baseline_val
python tools/run.py evaluate --model improved --data-root "/path/to/data-seq" --gpu 0 --work-dir outputs/improved_val
```

### 校验已有测试集预测

下面的命令使用 `pycocotools` 检查提交 CSV 的图像 ID、类别、分数与 COCO RLE 掩码。

```bash
python tools/validate_submission.py ../results/predictions/submission.csv --metadata assets/full_test_images.json
```

两份预测均覆盖全部 **2,112 张**无标注测试图。[改进版预测 CSV](results/predictions/submission.csv) · [基线预测 CSV](results/predictions/baseline_rgbd.csv)

## 运行结果

以下是两套方案在同一完整验证集的结果，共 **2,584 张**图像。主指标为 COCO 小目标掩码 AP（IoU 0.50–0.95），数值范围为 0–1。

| 指标 | RGB-D 基线 | 最终改进版 | 绝对提升 |
| --- | ---: | ---: | ---: |
| Mask APₛ | 0.324 | **0.594** | **+0.270** |
| 整体 Mask AP | 0.643 | **0.823** | +0.180 |
| AP50 | 0.866 | 0.934 | +0.068 |
| AP75 | 0.698 | 0.863 | +0.165 |
| APm | 0.698 | 0.845 | +0.147 |
| APl | 0.701 | 0.925 | +0.224 |

![完整验证集上基线与改进版的分割指标](results/reports/metric_comparison.png)

这些数值反映多阶段训练后的两套完整方案。验证集用于评估和选择权重。独立模块的贡献仍需用消融实验量化。[指标数据](results/metrics_comparison.json) · [实验记录索引](results/README.md)

### 分割案例

图中依次展示 RGB、深度、真实掩码、基线预测、改进版预测和检出变化。以验证图 `201983002` 为例，在分数与掩码 IoU 阈值均为 0.5 时，小目标匹配数从 31/46 增至 42/46，未匹配预测从 8 个降到 0 个。

![样例 201983002 的 RGB-D 输入、真实掩码和预测对比](results/reports/visualizations/cases/201983002.png)

密集场景仍有漏分割和相邻实例分离问题。样例 `201961005` 的正确匹配数从 89 降到 85。图集还提供漏检、未匹配预测和边界重叠的局部对照。[密集场景对照](results/reports/visualizations/cases/201961005.png) · [完整案例图集](results/reports/visualizations/index.html)

### 模型大小与推理效率

| 项目 | RGB-D 基线 | 最终改进版 |
| --- | ---: | ---: |
| 参数量 | 44,006,210 | 44,651,738 |
| 最佳权重文件大小 | 222.65 MiB | 180.32 MiB |

改进版在 RTX 4090 上以 FP32 运行全部测试图，历史平均用时约 **0.302 秒/图**。计时包含图像读取、预处理、模型和后处理，排除了前 5 张预热图像。这一记录对应改进版的单次全量测试。[测速记录](results/benchmark.json) · [训练曲线](results/reports/training_curves.png)

## 代码与材料

| 目录 | 内容 |
| --- | --- |
| `code/` | 源代码、模型配置、运行工具、依赖、复现文档和配对样例 |
| `results/` | 指标、图集、实验记录、两份预测 CSV 和文件哈希清单 |
