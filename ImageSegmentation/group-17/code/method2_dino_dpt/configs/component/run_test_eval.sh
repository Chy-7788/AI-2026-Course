#!/usr/bin/env bash
# ============================================================================
# 本地 test 集评测（用数据集自带的 test 标注，不用上 Kaggle）
# ============================================================================
#   bash configs/component/run_test_eval.sh <RUN_DIR> [PRED]
#   例：bash configs/component/run_test_eval.sh /data/work/runs/dino_dpt_v3_depth_s1
#
# 默认找 <RUN_DIR>/pred/test.segm.json；也可以直接给 PRED 前缀/路径。
# 先决条件：test 标注已合并（tools/merge_test_gt.py，只需一次）。
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

RUN_DIR=${1:?usage: run_test_eval.sh RUN_DIR [PRED]}
PRED=${2:-$RUN_DIR/pred/test}
GT=${GT:-/data/work/img_seg_datasets/annotations/test_gt.json}

if [ ! -f "$GT" ]; then
  echo "[init] merging test annotations -> $GT"
  .venv/bin/python tools/merge_test_gt.py --out "$GT"
fi

.venv/bin/python tools/eval_pred.py --pred "$PRED" --gt "$GT"
