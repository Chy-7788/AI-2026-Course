#!/usr/bin/env bash
# =============================================================================
# SAM2 mask-decoder 微调（原生 1024）+ 用检测框推理 + 本地评测
# =============================================================================
#   bash configs/component/run_sam2_finetune.sh train [EPOCHS]
#   bash configs/component/run_sam2_finetune.sh infer [CKPT] [PRED_JSON]
#   bash configs/component/run_sam2_finetune.sh eval  [CKPT]
#   bash configs/component/run_sam2_finetune.sh all
#
# Env: GPUS(8) SIZE(1024) EPOCHS(20) BS(1) WORKERS(8) LR(1e-4)
#      OUT(/data/work/runs/sam2_ft) PRED EVAL_PRED DATA_ROOT LIMIT DRY_RUN
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-all}
CKPT=${2:-}
GPUS=${GPUS:-8}
SIZE=${SIZE:-1024}   # 原生 1024，最大化复用预训练权重
SAM_CFG=${SAM_CFG:-configs/sam2.1/sam2.1_hiera_b+.yaml}
SAM_BASE=${SAM_BASE:-ckpts/sam2.1_hiera_base_plus.pt}
EPOCHS=${EPOCHS:-20}
BS=${BS:-1}
WORKERS=${WORKERS:-8}
LR=${LR:-1e-4}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}
OUT=${OUT:-/data/work/runs/sam2_ft}
SIZE_ARG=$SIZE
# 默认用 v5（thr0.4）的 test 预测
PRED=${PRED:-/data/work/runs/thr_sweep_v5/pred_0.4.segm.json}
GT=${GT:-$DATA_ROOT/annotations/test_gt.json}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python
mkdir -p "$OUT"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

do_train() {
  EPOCHS=${1:-$EPOCHS}
  echo "=========== [train] SAM2 decoder | size $SIZE | ${EPOCHS} ep | ${GPUS} gpu -> $OUT ==========="
  run .venv/bin/torchrun --nproc_per_node="$GPUS" --master_port=29590 \
    tools/sam2_finetune.py \
    --sam-config "$SAM_CFG" --sam-ckpt "$SAM_BASE" \
    --log-file "$OUT/train.log" \
    --data-root "$DATA_ROOT" --ann annotations/train.json --img-prefix rgb/train \
    --val-ann annotations/val.json --val-prefix rgb/val \
    --size "$SIZE" --epochs "$EPOCHS" --bs "$BS" --workers "$WORKERS" --lr "$LR" \
    --out "$OUT" --val-every 2 --log-every 50
}

do_infer() {
  local ckpt=${CKPT:-$OUT/last.pth}
  local pred=${2:-$PRED}
  echo "=========== [infer] $ckpt <- $pred ==========="
  run $PY tools/sam2_boxseg.py \
    --pred "$pred" --data-root "$DATA_ROOT" --img-prefix rgb/test \
    --sam-config "$SAM_CFG" --sam-base-ckpt "$SAM_BASE" \
    --sam-ckpt "$ckpt" --size "$SIZE" --out "$OUT/pred/test" \
    --limit "${LIMIT:-0}"
  echo "输出: $OUT/pred/test.segm.json"
}

do_eval() {
  local pred=${EVAL_PRED:-$OUT/pred/test.segm.json}
  echo "=========== [eval] $pred ==========="
  run $PY tools/eval_pred.py --pred "$pred" --gt "$GT"
}

case "$CMD" in
  train) do_train "${2:-}";;
  infer) do_infer;;
  eval) do_eval;;
  all) do_train; do_infer; do_eval;;
  *) echo "unknown: $CMD (train|infer|eval|all)" >&2; exit 1;;
esac
