#!/usr/bin/env bash
# ============================================================================
# 用 SAM2 细化检测结果的掩码，并在本地 test/val GT 上评估
# ============================================================================
#   bash configs/component/run_sam2_refine.sh <RUN_DIR|PRED> [split] [mode] [sam_type]
#   例：
#     bash configs/component/run_sam2_refine.sh /data/work/runs/dino_dpt_v3_depth_s1 test select s
#     bash configs/component/run_sam2_refine.sh /data/work/runs/dino_dpt_v3_depth_s1 test replace b+
#
# Env: LIMIT(0=全量) IOU_THR(0.3) SCORE_THR(0) MAX_PER_IMG(100) DEVICE(cuda)
#      CKPT_DIR(ckpts) OUT_ROOT(/data/work/runs/sam2_refine)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC=${1:?usage: run_sam2_refine.sh RUN_DIR|PRED [split] [mode] [sam_type]}
SPLIT=${2:-test}
MODE=${3:-select}
SAM_TYPE=${4:-s}
LIMIT=${LIMIT:-0}
IOU_THR=${IOU_THR:-0.3}
SCORE_THR=${SCORE_THR:-0.0}
MAX_PER_IMG=${MAX_PER_IMG:-100}
DEVICE=${DEVICE:-cuda}
CKPT_DIR=${CKPT_DIR:-ckpts}
OUT_ROOT=${OUT_ROOT:-/data/work/runs/sam2_refine}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}

case "$SAM_TYPE" in
  t)  CFG=configs/sam2.1/sam2.1_hiera_t.yaml;  FILE=sam2.1_hiera_tiny.pt ;;
  s)  CFG=configs/sam2.1/sam2.1_hiera_s.yaml;  FILE=sam2.1_hiera_small.pt ;;
  b+) CFG=configs/sam2.1/sam2.1_hiera_b+.yaml; FILE=sam2.1_hiera_base_plus.pt ;;
  l)  CFG=configs/sam2.1/sam2.1_hiera_l.yaml;  FILE=sam2.1_hiera_large.pt ;;
  *)  echo "sam_type must be t|s|b+|l" >&2; exit 1 ;;
esac
CKPT="$CKPT_DIR/$FILE"
[ -f "$CKPT" ] || { echo "!! 缺少权重 $CKPT，先按 README 下载" >&2; exit 1; }

# PRED 可以是 run 目录（自动拼 pred/<split>）或直接给 json/前缀
PRED=$SRC
if [ -d "$SRC" ]; then PRED="$SRC/pred/$SPLIT"; fi
TAG=$(basename "$(dirname "$PRED")")_$SPLIT
OUT=${OUT:-$OUT_ROOT/${TAG}_${MODE}_${SAM_TYPE}}

PY=.venv/bin/python
echo "=========== [sam2 refine] $PRED -> $OUT ==========="
$PY tools/sam2_refine.py --pred "$PRED" --data-root "$DATA_ROOT" --split "$SPLIT" \
  --sam-ckpt "$CKPT" --sam-config "$CFG" --out "$OUT" --mode "$MODE" \
  --iou-thr "$IOU_THR" --score-thr "$SCORE_THR" --max-per-img "$MAX_PER_IMG" \
  --device "$DEVICE" ${LIMIT:+--limit "$LIMIT"}

GT="$DATA_ROOT/annotations/${SPLIT}_gt.json"
[ "$SPLIT" = "val" ] && GT="$DATA_ROOT/annotations/val.json"
REFINED="$OUT/refined.segm.json"
if [ "${LIMIT:-0}" != "0" ]; then
  echo "=========== [eval] 基线（同一子集）==========="
  $PY tools/eval_pred.py --pred "$PRED" --gt "$GT" --img-ids-from "$REFINED"
fi
echo "=========== [eval] refined vs $GT ==========="
$PY tools/eval_pred.py --pred "$REFINED" --gt "$GT" --img-ids-from "$REFINED"
