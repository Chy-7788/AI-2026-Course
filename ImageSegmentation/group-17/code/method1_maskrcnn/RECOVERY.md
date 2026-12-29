# 恢复指南：元器件小目标实例分割（RGB-D + HHA）

> 本目录只包含**我们改动的代码**（约几百 KB），不含数据、权重、上游仓库。

---

## 一、目录内容

```
component-baseline/
├── configs/component/          实验配置（一个消融一个文件）
├── depth/                      自定义模块：深度/HHA 读取、融合 backbone、loss、采样器
│   ├── load_rgbd.py            LoadDepthFromFile / LoadHHAFromFile / DetDataPreprocessor4
│   ├── depth_stem.py           ResNetDepthStem（4 通道 stem）
│   ├── rgbd_fusion.py          双 ResNet 融合
│   ├── rgbd_swin_fusion.py     双 Swin + DS/DC 变形交叉注意力
│   ├── area_weight_mask_head.py  ★ 按 GT 掩码面积给小目标加权（最终版 loss）
│   ├── bce_dice_area_loss.py     ★ BCE + Dice，支持逐实例权重
│   ├── area_roi_sampler.py       ★ 面积加权 RoI 采样器
│   ├── make_hha.py             HHA 生成（SCALE=1e-4, height-clip 可调）
│   ├── expand_ckpt_4ch.py      COCO 权重 -> 4 通道
│   └── remap_ckpt_for_fusion.py  COCO 权重 -> 双分支（--duplicate dpt）
├── demo/run_demo.py            单图推理 + GT/预测对比可视化
├── patch_mmcv_nms.py           mmcv batched_nms 的 AMP dtype 补丁
├── to_kaggle_maskcsv.py        COCO results -> 比赛 CSV
├── visualize_preds.py / compare_one.py / match_area_stats.py ...
└── RECOVERY.md                 本文件
```

---

## 二、环境重建

```bash
# 1) mmdet v3.3.0
git clone https://github.com/open-mmlab/mmdetection.git -b v3.3.0
cd mmdetection

# 2) 若保留了 patch，直接 apply；否则按下面"文件放置"手动拷
git apply /path/mmdet_changes.patch

# 3) mmcv 2.1.0 —— 注意编译架构要含 8.9，否则 4090 上算子不可用
TORCH_CUDA_ARCH_LIST="8.9" pip install mmcv==2.1.0 --no-binary mmcv

# 4) 依赖
pip install torch==2.1.0+cu121 numpy==1.26.4 \
            opencv-python-headless==4.10.0.84 "setuptools<81"

# 5) AMP 下 batched_nms 的 dtype 补丁（每个 conda 环境一次）
python patch_mmcv_nms.py

# 6) 安装 mmdet
pip install -e .
```

---

## 三、文件放置与注册

```bash
MMDET=/path/to/mmdetection
SRC=/path/to/component-baseline

# 配置
mkdir -p $MMDET/configs/component
cp $SRC/configs/component/*.py $MMDET/configs/component/

# 自定义模块
cp $SRC/depth/load_rgbd.py            $MMDET/mmdet/datasets/transforms/
cp $SRC/depth/depth_stem.py           $MMDET/mmdet/models/backbones/
cp $SRC/depth/rgbd_fusion.py          $MMDET/mmdet/models/backbones/
cp $SRC/depth/rgbd_swin_fusion.py     $MMDET/mmdet/models/backbones/
cp $SRC/depth/area_weight_mask_head.py $MMDET/mmdet/models/roi_heads/mask_heads/
cp $SRC/depth/area_roi_sampler.py     $MMDET/mmdet/models/task_modules/samplers/
cp $SRC/depth/bce_dice_area_loss.py   $MMDET/mmdet/models/losses/

# 注册（各 __init__.py 末尾追加）
echo "from .load_rgbd import LoadDepthFromFile, LoadHHAFromFile, DetDataPreprocessor4" \
     >> $MMDET/mmdet/datasets/transforms/__init__.py
echo "from .depth_stem import ResNetDepthStem"                 >> $MMDET/mmdet/models/backbones/__init__.py
echo "from .rgbd_fusion import RGBDFusion"                     >> $MMDET/mmdet/models/backbones/__init__.py
echo "from .rgbd_swin_fusion import RGBDSwinFusion"            >> $MMDET/mmdet/models/backbones/__init__.py
echo "from .area_weight_mask_head import AreaWeightMaskHead"   >> $MMDET/mmdet/models/roi_heads/mask_heads/__init__.py
echo "from .area_roi_sampler import AreaWeightedSampler"       >> $MMDET/mmdet/models/task_modules/samplers/__init__.py
echo "from .bce_dice_area_loss import BCEDiceAreaLoss"         >> $MMDET/mmdet/models/losses/__init__.py
```

> ⚠️ 关键点（踩过的坑）
> - `ResNetDepthStem` 必须放在 `models/backbones/`（放 datasets/transforms 会循环导入）
> - 4 通道 stem 要重写 `_freeze_stages()`，否则 `model.train()` 会再次冻结新通道，深度等于没用
> - 采样器注册器是 **TASK_UTILS**，配置文件写在 **`model.train_cfg.rcnn.sampler`**
> - `masks.areas` 是 numpy **uint64**，转 torch 前要 `np.asarray(..., dtype=np.float32)`

---

## 四、数据准备

数据根目录（配置里的 `data_root`）：

```
/mnt/afs/liuzhaoxu_/img_seg_datasets_work/
├── rgb/{train,val,test}/*.png          1024x1024
├── depth/{train,val,test}/*.png        uint16，depth_scale_m = 0.0001
├── hha/{train,val,test}/*.png          make_hha.py 生成（RGB 三通道同尺寸）
└── annotations/{train,val,test}.json   单类 component
```

HHA 生成：

```bash
python depth/make_hha.py \
  --k 1910.81,1910.81,511.5,511.5 \
  --depth <data>/depth --out <data>/hha \
  --height-clip 0.01        # 单位米；元件高 1-3 mm，1 cm 足够；堆叠多可改 0.02~0.03
```

每个场景 8 个视角（`{scene}_v000..v007.png`），train/val/test 场景**不重叠**。

---

## 五、预训练权重

| 权重 | 来源 | 用途 |
|---|---|---|
| `mask_rcnn_r50_fpn_1x_coco.pth` | mmdet model zoo | 扩成 4 通道 |
| `mask_rcnn_r101_fpn_1x_coco.pth` | 同上 | R101 实验 |
| `mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_*.pth` | 同上 | ★ 最终用的 3x 权重 |
| `mask_rcnn_swin-t-p4-w7_fpn_1x_coco_*.pth` | 同上 | 早期 1x 权重 |

```bash
# 4 通道
python depth/expand_ckpt_4ch.py --src <coco.pth> --dst <out4ch.pth>

# 双分支（Swin）
python depth/remap_ckpt_for_fusion.py \
  --src <swin-t-3x.pth> --dst <swin_t_dual_3x.pth> --branch rgb --duplicate dpt
```

---

## 六、实验与结果（val）

| 实验 | 结构 | 分辨率 | AP | APs |
|---|---|---|---|---|
| E1 | R50 RGB | 1024 | 0.493 | 0.238 |
| E2 | R50 + 深度(4ch) | 1024 | 0.679 | 0.348 |
| E3 | R50 + 深度 | 1536 | 0.703 | 0.407 |
| E4 | R101 + 深度 | 1024 | 0.677 | 0.362 |
| E5 | 双流 R50+R18 | 1024 | 0.641 | 0.334 |
| E6 | 双 Swin + 注意力融合 | 1024 | 0.664 | 0.344 |
| E7 | 双 Swin + DS/DC + HHA | 1024 | 0.717 | 0.428 |
| E9 | R101 + 深度 | 1536 | 0.716 | 0.420 |
| E10 | + BCE/Dice 面积加权（错误口径） | 1024 | 0.709 | 0.466 |
| E11 | E10 + 3x 权重 | 1024 | 0.719 | 0.474 |
| **v2** | **GT 掩码面积加权（正确口径）** | 1024 | **0.726** | **0.479** |
| v2 | 同上 | 1536 | 0.740 | 0.521 |
| **final** | **v2 + RoI 采样器** | 2048 | **0.747** | **0.563** |

关键结论：
1. 深度（+46% APs）> 分辨率（+21%）> 结构改动（≈0）
2. 早期"面积加权"用 28x28 mask_target 面积（≈形状填充率），无效；改用 GT 掩码面积后 APs +0.05
3. 随机裁剪放大（zoom）在密集场景下**有害**（截断物体被误判为小目标）
4. 训练分辨率 1024→1536→2048 单调提升，1024 训练的模型直接放大推理反而掉分

---

## 七、命令速查

```bash
# 训练最终版
bash tools/dist_train.sh \
  configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py 8 \
  --work-dir runs/final_2048 \
  --cfg-options load_from=<swin_t_dual_3x.pth> cudnn_benchmark=True

# test 预测（COCO results，最终成绩依据）
bash tools/dist_test.sh \
  configs/component/mask-rcnn_swin-t_3x_2048_loss_roi_component.py <ckpt> 8 \
  --work-dir pred --cfg-options test_evaluator.outfile_prefix=pred/test

# 转比赛 CSV
python to_kaggle_maskcsv.py pred/test.segm.json submission.csv \
  --test-meta <data>/test_images.json

# 单图可视化对比
python demo/run_demo.py --rgb <img.png> --ann <val.json> --image-id <id> \
  --thr 0.05 --max-inst 200 --out-dir demo_out
```
