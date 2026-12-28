# 图像分割 - 第 17 组

> `code/method1_maskrcnn/`：Mask R-CNN 路线（R50-FPN 基线与双 Swin + HHA 改进版）；`code/method2_dino_dpt/`：DINOv2 + DPT 路线。
> 数据集单类 `component`，输入 RGB 1024×1024 + 配准深度；指标 Mask APₛ@[0.50:0.95]（COCO small，GT 掩码面积 < 32² = 1,024 px²）。

## 实验结果

验证集 2,584 张的 COCO 掩码评测结果：

| 路线 / 版本 | 模型与输入 | 分辨率 | **APₛ ↑** | **AP ↑** | 总参数 |
|---|---|---|---:|---:|---:|
| A · M0 | R50-FPN · RGB 基线 | 1024 / 1024 | 0.238 | 0.493 | 43.97 M |
| A · M1 | R50-FPN · RGB-D | 1024 / 1024 | 0.348 | 0.679 | 43.97 M |
| A · M2 | R50-FPN · RGB-D | 1536 / 1536 | 0.407 | 0.703 | 43.97 M |
| B · D0 | DINO-DPT · 基础 RGB | 1024 / 1024 | 0.317 | 0.633 | — |
| B · D1 | DINO-DPT · 基础 RGB-D | 1024 / 1024 | 0.484 | 0.756 | — |
| B · D2 | DINO-DPT · 改进 RGB-D | 1536 / 1536 | 0.538 | 0.761 | — |
| B · 最终版 | DINO-DPT · 最终 RGB-D | 1536 / 1536 | 0.620 | 0.817 | 113.9 M |
| **B · 最终版** | **DINO-DPT · 最终 RGB-D** | **2048 / 2048** | **0.626** | 0.807 | — |
| C · 最终版 | 双 Swin · HHA · 改进损失 | 2048 / 2048 | 0.563 | 0.747 | 83.29 M |

（路线 A：R50-FPN Mask R-CNN 基线 / + 深度；路线 B：DINOv2 ViT-B/14 + DPT 稠密掩码头，RGB-D 双流，S0 冻结热身 → S1 解冻全量；路线 C：双分支 Swin-T（RGB+HHA）DS/DC 融合 + 按 GT 掩码面积的小目标加权损失 + RoI 面积加权采样。）


## 可视化预测结果

三栏依次为：**GT 掩码（绿）｜RGB-only 基线（蓝）｜最终版 RGB-D + DS/DC + HHA（紫）**，标题括号内为该图实例数。

| 场景 | 图 |
|---|---|
| 小型贴片元件：GT 42 ｜ 基线 40 ｜ 最终版 41 | ![demo 42](results/demo_42_chips.png) |
| 密集小元件：GT 84 ｜ 基线 80 ｜ 最终版 85 | ![demo 84](results/demo_84_small_chips.png) |
| 引脚类细长件：GT 83 ｜ 基线 90 ｜ 最终版 83 | ![demo 83](results/demo_83_pins.png) |
| 连接器：GT 49 ｜ 基线 79 ｜ 最终版 49 | ![demo 49](results/demo_49_connectors.png) |

## 环境配置

### 方法 1：Mask R-CNN 路线（R50-FPN / 双 Swin + HHA）

- Linux，Python 3.10，PyTorch 2.1.0+cu121，mmcv 2.1.0（源码编译），mmdetection 3.3.0，mmengine 0.10.7
- numpy 1.26.4，opencv-python-headless 4.10.0.84，setuptools<81
- GPU：H100 80GB ×8（DDP 训练）

```bash
git clone https://github.com/open-mmlab/mmdetection.git -b v3.3.0
cd mmdetection

# mmcv 2.1.0（源码编译，TORCH_CUDA_ARCH_LIST 需含实际 GPU 架构）
TORCH_CUDA_ARCH_LIST="8.9" pip install mmcv==2.1.0 --no-binary mmcv

pip install torch==2.1.0+cu121 numpy==1.26.4 \
            opencv-python-headless==4.10.0.84 "setuptools<81"

# 自定义模块放置 + 注册（SRC = .../code/method1_maskrcnn）
SRC=code/method1_maskrcnn
cp $SRC/configs/component/*.py        configs/component/
cp $SRC/depth/load_rgbd.py            mmdet/datasets/transforms/
cp $SRC/depth/depth_stem.py           mmdet/models/backbones/
cp $SRC/depth/rgbd_fusion.py          mmdet/models/backbones/
cp $SRC/depth/rgbd_swin_fusion.py     mmdet/models/backbones/
cp $SRC/depth/area_weight_mask_head.py mmdet/models/roi_heads/mask_heads/
cp $SRC/depth/area_roi_sampler.py     mmdet/models/task_modules/samplers/
cp $SRC/depth/bce_dice_area_loss.py   mmdet/models/losses/

echo "from .load_rgbd import LoadDepthFromFile, LoadHHAFromFile, DetDataPreprocessor4" >> mmdet/datasets/transforms/__init__.py
echo "from .depth_stem import ResNetDepthStem"                 >> mmdet/models/backbones/__init__.py
echo "from .rgbd_fusion import RGBDFusion"                     >> mmdet/models/backbones/__init__.py
echo "from .rgbd_swin_fusion import RGBDSwinFusion"            >> mmdet/models/backbones/__init__.py
echo "from .area_weight_mask_head import AreaWeightMaskHead"   >> mmdet/models/roi_heads/mask_heads/__init__.py
echo "from .area_roi_sampler import AreaWeightedSampler"       >> mmdet/models/task_modules/samplers/__init__.py
echo "from .bce_dice_area_loss import BCEDiceAreaLoss"         >> mmdet/models/losses/__init__.py

python $SRC/patch_mmcv_nms.py      # AMP 下 mmcv batched_nms 的 dtype 补丁
pip install -e .
```

### 方法 2：DINOv2 + DPT 路线

- Python 3.11，PyTorch 2.1.0+cu121，torchvision 0.16.0
- mmcv 2.1.0（源码编译），mmdet 3.3.0（dev 安装），mmengine 0.10.4，numpy 1.26.4

```bash
git clone https://github.com/open-mmlab/mmdetection.git -b v3.3.0
cd mmdetection
# 以 dev 形式安装 mmdet 3.3.0 及上述依赖后，
# 把 code/method2_dino_dpt/ 内的 configs/、mmdet/、tools/ 覆盖到 mmdetection 源码根目录
cp -r code/method2_dino_dpt/{configs,mmdet,tools} .
# 细节见 code/method2_dino_dpt/configs/component/DINO_DPT_README.md
```

## 运行命令

### 方法 1：Mask R-CNN 路线

```bash
# 1) HHA 生成（训练双 Swin + HHA 版本需要；data_root 下有 rgb/ depth/ hha/ annotations/）
python code/method1_maskrcnn/depth/make_hha.py \
  --k 1910.81,1910.81,511.5,511.5 \
  --depth <data_root>/depth --out <data_root>/hha --height-clip 0.01

# 2) 预训练权重：Swin-T COCO ms-crop 3x -> 双分支
wget https://download.openmmlab.com/mmdetection/v2.0/swin/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth
python code/method1_maskrcnn/depth/remap_ckpt_for_fusion.py \
  --src mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth \
  --dst swin_t_dual_3x.pth --branch rgb --duplicate dpt

# 3) 训练最终版（2048）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PORT=29920 \
bash tools/dist_train.sh \
    configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py 8 \
    --work-dir runs/final_swint_3x_2048_loss_roi \
    --cfg-options load_from=/path/to/swin_t_dual_3x.pth cudnn_benchmark=True
# 其它版本：..._awhead_component.py（1024）、..._awhead_1536_component.py（1536）；
# R50 基线：mask-rcnn_r50_fpn_1x_component.py（RGB）/ mask-rcnn_r50_fpn_d4_component.py（RGB-D）/
#           mask-rcnn_r50_fpn_d4_1536_component.py（1536）

# 4) 测试集推理 -> COCO results -> 提交 CSV
bash tools/dist_test.sh \
  configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py <ckpt> 8 \
  --work-dir pred_final --cfg-options test_evaluator.outfile_prefix=pred_final/test
python code/method1_maskrcnn/to_kaggle_maskcsv.py pred_final/test.segm.json submission.csv \
  --test-meta <data_root>/test_images.json
```

### 方法 2：DINOv2 + DPT 路线

```bash
cd mmdetection   # 已覆盖 code/method2_dino_dpt 内文件

# 1) 初始化预训练权重
python tools/merge_init_v7.py
python tools/merge_init_ckpt.py

# 2) 两阶段训练（S0: 冻结主干热身 4 epoch -> S1: 解冻全量 24 epoch，2048 输入）
NNODES=3 bash configs/component/run_dino_dpt_v8.sh all
# 输出：/data/work/runs/dino_dpt_v8_{rgb_s0,depth_s1}/

# 3) 测试 + 导出提交
bash configs/component/run_test_export_thr.sh \
  configs/component/dino_dpt_vitb14_depth_v8_component.py \
  /data/work/runs/dino_dpt_v8_depth_s1/best_coco_segm_mAP_s_epoch_24.pth \
  0.4 /data/work/runs/submit_v8
# -> $OUT/submission/submission.csv
```
