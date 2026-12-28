## 环境配置
- Python 3.11, PyTorch 2.1.0+cu121, torchvision 0.16.0
- mmcv 2.1.0, mmdet 3.3.0, mmengine 0.10.4
- numpy 1.26.4

以dev形式从源码安装mmdet 3.3.0，然后把压缩包内文件覆盖到mmdetection源码根目录即可。

## 初始化预训练权重
```bash
python tools/merge_init_v7.py
python tools/merge_init_ckpt.py
```

## 训练
```bash
NNODES=3 bash configs/component/run_dino_dpt_v8.sh all
```
输出至 `/data/work/runs/dino_dpt_v8_{rgb_s0,depth_s1}/`。

## 测试 + 导出提交
```bash
bash configs/component/run_test_export_thr.sh \
  configs/component/dino_dpt_vitb14_depth_v8_component.py \
  /data/work/runs/dino_dpt_v8_depth_s1/best_coco_segm_mAP_s_epoch_24.pth \
  0.4 /data/work/runs/submit_v8
# -> $OUT/submission/submission.csv
```
