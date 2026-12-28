#!/usr/bin/env bash
# =============================================================================
# 翻转 TTA：测试（原图 + 水平翻转）→ 融合 → 评测 → 导出 CSV
# =============================================================================
#   bash configs/component/run_test_export_flip_tta.sh [CONFIG] [CKPT] [THR] [OUT]
#
# 默认：
#   CONFIG = v8 depth
#   CKPT   = dino_dpt_v8_depth_s1 里最新的 best
#   THR    = 0.4
#   OUT    = /data/work/runs/submit_v8_flip
#
# Env: GPUS(8) EVAL(1) FLIP_CONFIG FLIP_WEIGHT(0.9) NO_ADD(0) IOU(0.5)
#      DATA_ROOT DRY_RUN
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

CONFIG=${1:-configs/component/dino_dpt_vitb14_depth_v8_component.py}
CKPT=${2:-}
THR=${3:-0.4}
GPUS=${GPUS:-8}
EVAL=${EVAL:-1}
OUT=${4:-/data/work/runs/submit_v8_flip}
# 翻转视图配置：由 CONFIG 自动推导（xxx_component.py -> xxx_flip_tta_component.py）
if [ -z "${FLIP_CONFIG:-}" ]; then
  _guess=$(echo "$CONFIG" | sed 's/_component\.py$/_flip_tta_component.py/')
  if [ -f "$_guess" ]; then
    FLIP_CONFIG="$_guess"
  else
    FLIP_CONFIG=configs/component/dino_dpt_vitb14_depth_v8_flip_tta_component.py
  fi
fi
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}
GT=${GT:-$DATA_ROOT/annotations/test_gt.json}
FLIP_WEIGHT=${FLIP_WEIGHT:-0.9}
IOU=${IOU:-0.5}
NO_ADD=${NO_ADD:-0}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python
mkdir -p "$OUT/pred"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

if [ -z "$CKPT" ]; then
  # 从 CONFIG 推断 run 目录：dino_dpt_v8_depth_* -> runs/dino_dpt_v8_depth_s1
  VER=$(basename "$CONFIG" | grep -oE 'v[0-9]+[a-z]?_' | head -1 | tr -d '_')
  if [ -n "${VER:-}" ]; then
    RUN_DIR=${RUN_DIR:-/data/work/runs/dino_dpt_${VER}_depth_s1}
    CKPT=$(ls -1t "$RUN_DIR"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
  fi
fi
if [ -z "$CKPT" ] || { [ ! -f "$CKPT" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
  echo "!! checkpoint not found: '$CKPT'" >&2; exit 1
fi

EVAL_OPTS=()
if [ "$EVAL" = "1" ]; then
  EVAL_OPTS=("test_evaluator.ann_file=$GT" "test_evaluator.format_only=False")
fi

echo "config: $CONFIG"
echo "ckpt  : $CKPT"
echo "thr   : $THR | gpus $GPUS | flip-weight $FLIP_WEIGHT | iou $IOU | add-flip-only $([ "$NO_ADD" = "1" ] && echo no || echo yes)"
echo "out   : $OUT"

echo "=========== [1/5] 原图视图 ==========="
run bash tools/dist_test_multi.sh "$CONFIG" "$CKPT" "$GPUS" \
  --work-dir "$OUT/log_base" --cfg-options \
    "model.test_cfg.mask_thr_binary=$THR" \
    "test_evaluator.outfile_prefix=$OUT/pred/base" \
    "${EVAL_OPTS[@]}"

echo "=========== [2/5] 翻转视图（只写预测，不评测）==========="
echo "  note: 翻转视图的框是镜像坐标，评测无意义；由第 3 步反翻转后融合"
run bash tools/dist_test_multi.sh "$FLIP_CONFIG" "$CKPT" "$GPUS" \
  --work-dir "$OUT/log_flip" --cfg-options \
    "model.test_cfg.mask_thr_binary=$THR" \
    "test_evaluator.outfile_prefix=$OUT/pred/flip"

echo "=========== [3/5] 融合 ==========="
NOADD_ARG=()
[ "$NO_ADD" = "1" ] && NOADD_ARG=(--no-add)
run $PY tools/merge_flip_tta.py \
  --base "$OUT/pred/base.segm.json" \
  --flip "$OUT/pred/flip.segm.json" \
  --out  "$OUT/pred/test.segm.json" \
  --iou "$IOU" --flip-weight "$FLIP_WEIGHT" \
  --save-flip-unmirrored "$OUT/pred/flip_unmirrored.segm.json" \
  ${NOADD_ARG[@]+"${NOADD_ARG[@]}"} \
  --img-meta "$DATA_ROOT/test_images.json" --workers "${WORKERS:-16}"

echo "=========== [4/5] 评测 ==========="
echo "--- 原图视图 ---"
run $PY tools/eval_pred.py --pred "$OUT/pred/base.segm.json" --gt "$GT" || true
echo "--- 翻转视图（已反翻转）---"
run $PY tools/eval_pred.py --pred "$OUT/pred/flip_unmirrored.segm.json" --gt "$GT" || true
echo "--- 翻转 TTA 融合后 ---"
run $PY tools/eval_pred.py --pred "$OUT/pred/test.segm.json" --gt "$GT" || true

if [ "${EVAL_PROXY:-0}" = "1" ]; then :; fi

echo "=========== [5/5] 导出提交 ==========="
run $PY tools/export_submission.py --pred "$OUT/pred/test" \
  --data-root "$DATA_ROOT" --out "$OUT" --format kaggle --max-instances 100
run $PY tools/check_submission.py --csv "$OUT/submission/submission.csv" \
  --data-root "$DATA_ROOT"
echo "提交文件: $OUT/submission/submission.csv"
