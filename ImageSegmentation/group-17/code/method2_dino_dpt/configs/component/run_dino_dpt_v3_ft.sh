#!/usr/bin/env bash
# v3 depth warm-restart fine-tune (12 epochs, cosine, lr 2e-5)
#
#   bash configs/component/run_dino_dpt_v3_ft.sh smoke    # 单卡 1 iter
#   bash configs/component/run_dino_dpt_v3_ft.sh all      # 训练 -> test -> 导出
#   bash configs/component/run_dino_dpt_v3_ft.sh train
#   bash configs/component/run_dino_dpt_v3_ft.sh test [CKPT]
#   bash configs/component/run_dino_dpt_v3_ft.sh export
#
# 输出：
#   /data/work/runs/dino_dpt_v3_depth_s1_ft
#   <FT_DIR>/pred/test , <FT_DIR>/pred/submission
#
# Env: GPUS DATA_ROOT FT_DIR EPOCHS LR LOAD_FROM EXTRA_CFG NUM_WORKERS
#      CUDNN_BENCH PRED OUT SUBMIT_FORMAT MAX_INSTANCES SUBMIT_SCORE_THR
#      CHECK_DECODE DRY_RUN SMOKE_BATCH SMOKE_SIZE SMOKE_CPU
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-all}
STAGE_CKPT=${2:-}
CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_depth_v3_ft.py}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
FT_DIR=${FT_DIR:-/data/work/runs/dino_dpt_v3_depth_s1_ft}
EPOCHS=${EPOCHS:-12}
LR=${LR:-2e-5}
PRED=${PRED:-$FT_DIR/pred/test}
OUT=${OUT:-$FT_DIR/pred/submission}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi
}

extra=()
[ -n "${EXTRA_CFG:-}" ] && extra=(${EXTRA_CFG})
[ -n "${NUM_WORKERS:-}" ] && extra+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                     "val_dataloader.num_workers=$NUM_WORKERS")
[ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")

latest_ckpt() { ls -1t "$1"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true; }

do_train() {
  echo "=========== [FINETUNE] ${EPOCHS} epochs, lr ${LR} -> $FT_DIR ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$FT_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$EPOCHS" \
      "optim_wrapper.optimizer.lr=$LR" \
      "param_scheduler.1.T_max=$EPOCHS" \
      "param_scheduler.1.end=$EPOCHS" \
      ${LOAD_FROM:+"load_from=$LOAD_FROM"} \
      ${extra[@]+"${extra[@]}"}
}

resolve_ckpt() {
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  [ -z "$ckpt" ] && ckpt=$(latest_ckpt "$FT_DIR")
  [ -z "$ckpt" ] && [ -f "$FT_DIR/last_checkpoint" ] && ckpt=$(cat "$FT_DIR/last_checkpoint")
  [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ] && ckpt="$FT_DIR/best_coco_segm_mAP_s_epoch_${EPOCHS}.pth"
  if [ -z "$ckpt" ] || { [ ! -f "$ckpt" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
    echo "!! no fine-tune checkpoint under $FT_DIR" >&2; exit 1
  fi
  printf '%s' "$ckpt"
}

do_test() {
  local ckpt; ckpt=$(resolve_ckpt)
  echo "=========== [test] $ckpt ==========="
  run bash tools/dist_test.sh "$CONFIG" "$ckpt" "$GPUS" \
    --cfg-options "test_evaluator.outfile_prefix=$PRED"
}

do_export() {
  echo "=========== [export] ==========="
  run $PY tools/export_submission.py --pred "$PRED" --data-root "$DATA_ROOT" \
    --out "$OUT" --format "${SUBMIT_FORMAT:-kaggle}" \
    --max-instances "${MAX_INSTANCES:-100}" \
    --score-thr "${SUBMIT_SCORE_THR:-0.0}"
  run $PY tools/check_submission.py --csv "$OUT/submission.csv" \
    --data-root "$DATA_ROOT" ${CHECK_DECODE:+--decode}
  echo "提交文件: $OUT/submission.csv"
}

case "$CMD" in
  smoke)
    run $PY tools/smoke_dino_dpt.py --config "$CONFIG" --channels 4 \
      --batch "${SMOKE_BATCH:-1}" --size "${SMOKE_SIZE:-1024}" ${SMOKE_CPU:+--cpu}
    ;;
  train) do_train ;;
  test) do_test ;;
  export) do_export ;;
  all) do_train; do_test; do_export ;;
  *) echo "unknown command: $CMD (smoke|train|test|export|all)" >&2; exit 1 ;;
esac
