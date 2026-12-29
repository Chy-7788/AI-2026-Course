#!/usr/bin/env bash
# ============================================================================
# 用指定的 mask_thr_binary 跑 test，并导出提交 CSV（独立目录，不影响任何现有结果）
# ============================================================================
#   bash configs/component/run_test_export_thr.sh                       # v5 + 0.4
#   bash configs/component/run_test_export_thr.sh CONFIG CKPT 0.4 OUT
#
# Env: GPUS(1) DATA_ROOT EVAL(0=只导出,1=同时本地评测) DRY_RUN
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG=${1:-configs/component/dino_dpt_vitb14_depth_v5_component.py}
CKPT=${2:-}
THR=${3:-0.4}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}
EVAL=${EVAL:-1}
OUT=${4:-/data/work/runs/submit_thr${THR}}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python

[ -z "$CKPT" ] && CKPT=$(ls -1t /data/work/runs/dino_dpt_v5_depth_s1/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
if [ -z "$CKPT" ] || { [ ! -f "$CKPT" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
  echo "!! checkpoint not found: '$CKPT'" >&2; exit 1
fi
mkdir -p "$OUT/pred" "$OUT/submission"

echo "config: $CONFIG"
echo "ckpt  : $CKPT"
echo "thr   : $THR  | gpus $GPUS | eval $EVAL"
echo "out   : $OUT"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

EVAL_OPTS=("model.test_cfg.mask_thr_binary=$THR"
           "test_evaluator.outfile_prefix=$OUT/pred/test")
if [ "$EVAL" = "1" ]; then
  EVAL_OPTS+=("test_evaluator.ann_file=$DATA_ROOT/annotations/test_gt.json"
              "test_evaluator.format_only=False")
fi

echo "=========== [test] thr=$THR ==========="
run bash tools/dist_test.sh "$CONFIG" "$CKPT" "$GPUS" \
  --work-dir "$OUT/log" --cfg-options "${EVAL_OPTS[@]}"

echo "=========== [export] ==========="
run $PY tools/export_submission.py --pred "$OUT/pred/test" \
  --data-root "$DATA_ROOT" --out "$OUT/submission" --format kaggle --max-instances 100
run $PY tools/check_submission.py --csv "$OUT/submission/submission.csv" \
  --data-root "$DATA_ROOT"

echo "提交文件: $OUT/submission/submission.csv"
