# DINOv2 + DPT 实验说明（/data/work 版本）

所有路径都在 `/data/work/` 下（`/data` 即 AFS 挂载点）。

## 0. 目录约定

```
/data/work/
├── img_seg_datasets/                 # 原始数据集（rgb/ depth/ 分片 annotations/ test_images.json）
│   └── annotations/{train,val,test}.json   # prepare_coco.py 生成的合并标注
├── mmdetection/                      # 代码 + .venv + ckpts
└── runs/dino_dpt_vitb14/             # 训练输出（默认 work-dir）
```

## 1. 环境

`/data/work/mmdetection/.venv`（约 5.2G）：torch 2.1.0+cu121、mmcv 2.1.0（源码编译，仅 sm_90）、
mmengine 0.10.4、numpy 1.26.4、mmdet 3.3.0（用 `PYTHONPATH=.`）。

换卡需重编 mmcv：
`MAX_JOBS=64 CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.0;9.0" uv pip install --python .venv/bin/python --reinstall --no-build-isolation --no-binary mmcv mmcv==2.1.0`

## 2. 数据准备

```bash
cd /data/work
python mmdetection/.venv/bin/python prepare_coco.py --root /data/work/img_seg_datasets
```

只**新增** `annotations/{train,val,test}.json`，不动任何原始文件：
train 14,432 图 / 448,469 实例；val 2,584 / 73,421；test 2,112 图。
小目标（分割面积 <32²）：train 11.0%、val 15.0%。

## 3. 模型

```
img 1024² → pad 1036 (74×14)
  DINOv2 ViT-B/14（S0 全冻结 / S1 解冻最后 4 块）
    ├─ SimpleFPN（1/7,1/14,1/28,1/56）→ DINO enc/dec → 框
    └─ DPT（取 block 2/5/8/11）→ 1/4 稠密特征 → RoIAlign → FCNMaskHead → mask
```

* ViT/DPT/mask head 用 **bfloat16**，DINO transformer 强制 **float32**（mmcv 的
  `ms_deform_attn`、`sigmoid_focal_loss` 无 bf16 内核）；ViT 注意力走 **Flash Attention**。
* 参数 128.9M（S0 可训 42.3M，S1 可训 70.7M）；bs2 显存 S0 约 9.5G / S1 约 12G。

## 4. 训练

**一键两阶段（推荐）**：

```bash
cd /data/work/mmdetection
bash configs/component/run_s0_s1.sh          # S0 4 epoch -> 自动选 best -> S1 24 epoch
```

常用覆盖：

```bash
S0_EPOCHS=2 S1_EPOCHS=12 GPUS=4 bash configs/component/run_s0_s1.sh
SKIP_S0=1 S0_DIR=/data/work/runs/dino_dpt_s0 bash configs/component/run_s0_s1.sh  # 只跑 S1
DRY_RUN=1 bash configs/component/run_s0_s1.sh                                     # 只打印命令
```

**分阶段手动跑**：

```bash
# S0：ViT 全冻结，先看检测是否 work
CONFIG=configs/component/dino_dpt_vitb14_component.py \
  bash configs/component/run_dino_dpt.sh train

# S1：从 S0 的 best 继续（LOAD_FROM 会转成 --cfg-options load_from=...）
LOAD_FROM=/data/work/runs/dino_dpt_s0/best_coco_segm_mAP_s_epoch_4.pth \
CONFIG=configs/component/dino_dpt_vitb14_s1_component.py \
WORK_DIR=/data/work/runs/dino_dpt_s1 \
  bash configs/component/run_dino_dpt.sh train
```

默认 `num_workers=8`、`cudnn_benchmark=True`（两份 config 里已设），
可用 `NUM_WORKERS=4 CUDNN_BENCH=False` 覆盖。

默认 8 卡 × bs2、24 epoch、AdamW(1e-4)、milestones [16,22]，输出到
`/data/work/runs/dino_dpt_vitb14/`。可用 `GPUS / WORK_DIR / CKPT` 覆盖。

loss 曲线：`work_dirs/<name>/<timestamp>/vis_data/scalars.json`

```bash
python tools/analysis_tools/analyze_logs.py plot_curve \
  /data/work/runs/dino_dpt_vitb14/xxx/vis_data/scalars.json \
  --keys loss loss_mask grad_norm --out /tmp/loss.png
```

## 5. 测试与提交

```bash
# test 集推理（输出 test.bbox.json / test.segm.json）
bash configs/component/run_dino_dpt.sh test /data/work/runs/dino_dpt_vitb14/best_coco_segm_mAP_s_epoch_24.pth

# 生成两份提交文件
bash configs/component/run_dino_dpt.sh export
```

产物：
* `submission/submission_masks.json` —— COCO results（课程线下评分用）
* `submission/submission.csv` —— **Kaggle 格式**：`image_id,PredictionString`，
  `PredictionString` 是 JSON 列表 `[{"category_id":1,"score":0.9,
  "segmentation":{"size":[1024,1024],"counts":"<压缩 RLE>"}}]`，
  每图最多 100 个实例，无检测填 `[]`。

Kaggle 竞赛要求（https://www.kaggle.com/competitions/rgb-d-333）：
* 指标：Mask AP@[0.50:0.95]（页面强调"小目标"）；
* 每队 10 人，一个 Kaggle 账号，每天最多 10 次提交；
* 只能用本数据集，val 不得并入 train，test 只用于推理；
* 公开榜按 30% 测试集算，最终成绩按另外 70%。

导出后自检：`tools/check_submission.py`（脚本已自动调用）。

## 6. 已知限制

1. `ckpts/mask_rcnn_r50_coco.pth` 官方 URL 404，掩码头随机初始化。
2. `save_best='coco/segm_mAP_s'`，val 中小目标占 15%，正常情况下不会为 -1。

## 8. RGB-D 变种（双流 DINOv2，特征相加）

新增文件（不改任何既有实现）：

```
mmdet/models/backbones/dinov2_dual_vit.py          DINOv2DualViT：深度复制成 3 通道，过同一个 patch_embed
mmdet/models/data_preprocessors/rgbd_preprocessor.py  RGBDPreprocessor：4 通道 + 正确的 BGR→RGB
configs/component/dino_dpt_vitb14_depth_component.py
configs/component/run_dino_dpt_depth.sh
```

* 零新增参数，`init_all.pth` 直接复用；
* 融合方式：`feat = norm(rgb) + norm(depth)`（4 个取层点）；
* 输出目录与 RGB 分开：`/data/work/runs/dino_dpt_depth_s0`、`..._s1`。

**一条命令跑完（推荐）**：

```bash
bash configs/component/run_s0_s1_depth.sh          # S0 4ep -> 自动选 best -> S1 24ep
bash configs/component/run_s0_s1_depth.sh all      # 再接着 test + 导出提交
SKIP_S0=1 bash configs/component/run_s0_s1_depth.sh all   # 复用已有 S0
DRY_RUN=1 bash configs/component/run_s0_s1_depth.sh all   # 只看命令
```

**分步命令**：

```bash
bash configs/component/run_dino_dpt_depth.sh smoke      # 单卡 1 iter
bash configs/component/run_dino_dpt_depth.sh train-s0   # 冻结 ViT，4 epoch
bash configs/component/run_dino_dpt_depth.sh train-s1   # 解冻后 4 块，24 epoch
bash configs/component/run_dino_dpt_depth.sh test <CKPT>
bash configs/component/run_dino_dpt_depth.sh export
```

## 9. v2：DA-V2 DPT 头 + 56×56 掩码（RGB-D）

新增文件：

```
mmdet/models/necks/dpt_head_v2.py                  DA-V2 DPT 头的 1:1 复刻（projects/resize_layers/
                                                   scratch.layer1-4_rn/refinenet1-4/output_conv1）
tools/convert_dav2_head.py                         把 depth_head.* 映射成 dpt.*
configs/component/dino_dpt_vitb14_depth_v2_component.py
```

相对 v1（depth）的改动（单变量：只换 DPT）：
* DPT 换成 DA-V2 结构，初始化改为 `init_all_v2.pth`（DA-V2 的 DPT 是在 DINOv2 特征上训的，匹配）；
* 掩码分支**保持和 Mask R-CNN 基线一致**：RoIAlign 14×14 → mask 28×28，`mask_size=28`；
* 唯一变化是 RoI 特征来源：DA-V2 融合特征（stride 2）而不是 mmseg DPT（stride 4）。

可选开关（用 EXTRA_CFG 传）：
* 想让掩码更细：`model.mask_roi_extractor.roi_layer.output_size=28 model.mask_size=56`
* DA 头太吃显存：`model.dpt.out_stride=4 model.mask_roi_extractor.featmap_strides=[4]`

准备权重（只需一次）：

```bash
# 在能上 HF 的机器上下载，然后放到 /data/work/mmdetection/ckpts/
wget https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth
# 国内可用：https://hf-mirror.com/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth

cd /data/work/mmdetection
python tools/convert_dav2_head.py --init ckpts/init_all.pth \
    --dav2 ckpts/depth_anything_v2_vitb.pth --out ckpts/init_all_v2.pth
```

训练 / 测试 / 导出（专用脚本）：

```bash
bash configs/component/run_dino_dpt_depth_v2.sh smoke   # 单卡 1 iter
bash configs/component/run_dino_dpt_depth_v2.sh all     # S0 -> S1 -> test -> 导出
```

