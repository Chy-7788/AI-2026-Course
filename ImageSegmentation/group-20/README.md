# 电子元器件 RGB-D 小目标实例分割

本文件夹包含 **Mask2Former RGB-D 基线**与**最终改进版**的代码、固定配置、完整 test CSV、验证证据和配对 Demo。

## 结果

以下为全部 **2,584 张 val 图**上的 COCO 实例掩码指标，范围为 0–1。主指标为 Mask APₛ@[0.50:0.95]。

| 模型                   |       APₛ |   Mask AP |      AP50 |      AP75 |       APm |       APl |
| ---------------------- | --------: | --------: | --------: | --------: | --------: | --------: |
| Mask2Former RGB-D 基线 |     0.324 |     0.643 |     0.866 |     0.698 |     0.698 |     0.701 |
| 最终改进版             | **0.594** | **0.823** | **0.934** | **0.863** | **0.845** | **0.925** |
| 绝对差值               |    +0.270 |    +0.180 |    +0.068 |    +0.165 |    +0.147 |    +0.224 |

![完整验证集指标对比](reports/metric_comparison.png)

![RGB-D 输入、真实掩码与改进前后预测](reports/visualizations/cases/201961005.png)

完整案例图集可在克隆后用浏览器打开。[配对案例图集](reports/visualizations/index.html)

改进包含独立几何分支、有效性门控、多尺度残差融合、小目标局部与边界监督、候选质量排序。上表比较的是经过多阶段训练的完整方案结果；**尚未完成系统的单模块消融**，不能把全部提升归因于某个结构。训练只用 train，val 用于评估与选模；test 无标注，仅输出预测。

## 主要内容

```text
README.md                    使用入口与结果概览
project_summary.md           项目总结
configs/                     基线、改进训练及最终评估配置
rgbd/                        深度读取、预处理、几何编码与门控融合
small_target/                小目标增强、局部监督与辅助训练模块
tools/                       训练、评估、预测、测速、校验
scripts/                     nohup 训练与自动验证入口
predictions/                 基线与最终改进版的完整 test CSV
examples/                    12 张 val、2 张 test 的配对输入
demo/                        改进前后真实推理与可视化入口
reports/                     图集及配对案例
results/                     指标、来源记录与原始验证证据
assets/                      固定深度统计、test 元数据、任务要求
environment/                 环境安装与版本记录
docs/                        方法、数据、复现与要求映射说明
```

全量评估或训练需要用 `--data-root` 指向课程提供的完整 `data-seq/`。仓库中的 `examples/` 用于配对 Demo。

## 快速使用

在本文件夹根目录执行，先进入已安装项目依赖的 Python 环境，例如 `conda activate seq`。环境版本及安装步骤见 [environment/INSTALL.md](environment/INSTALL.md)。命令中的 `--gpu 0` 指物理 GPU 0，可按实际授权设备更改。

重新运行 Demo 或评估前，向第 20 组获取模型权重，将 `baseline_rgbd.pth` 和 `improved_rgbd.pth` 放到组目录下的 `weights/`。运行包自检或重做阶段训练还需要对应的 `baseline_init.pth` 和 `improved_init.pth`。[权重与复现说明](docs/reproducibility.md)

```bash
# 检查文件、权重和配置，不启动训练。
python tools/verify_package.py --check-configs

# 检查完整提交文件：位置参数是 CSV 路径。
python tools/validate_submission.py predictions/submission.csv --metadata assets/full_test_images.json

# 用随包 RGB-D 样例重新生成改进前后图集。
python demo/run_demo.py --data-root examples --gpu 0

# 完整 val 复核：将路径替换为真实完整数据目录。
python tools/run.py evaluate --model baseline --data-root /path/to/data-seq --gpu 0 --work-dir outputs/baseline_val
python tools/run.py evaluate --model improved --data-root /path/to/data-seq --gpu 0 --work-dir outputs/improved_val
```


