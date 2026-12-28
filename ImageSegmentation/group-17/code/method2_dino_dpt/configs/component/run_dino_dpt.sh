#!/usr/bin/env bash
# One-stop driver for the DINOv2+DPT experiment.
#
#   bash configs/component/run_dino_dpt.sh train            # 8-GPU training
#   bash configs/component/run_dino_dpt.sh test  <CKPT>    # inference on test split
#   bash configs/component/run_dino_dpt.sh export          # build submission files
#   bash configs/component/run_dino_dpt.sh all   <CKPT>    # test + export
#
# Environment overrides:
#   CONFIG   default configs/component/dino_dpt_vitb14_component.py
#   GPUS     default 8
#   WORK_DIR default /data/work/runs/dino_dpt_vitb14
#   DATA_ROOT default /data/work/img_seg_datasets/
#   LOAD_FROM optional checkpoint to start from (e.g. the S0 best)
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-train}
CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_component.py}
GPUS=${GPUS:-8}
WORK_DIR=${WORK_DIR:-/data/work/runs/dino_dpt_vitb14}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
PRED=${PRED:-$WORK_DIR/pred/test}

export PYTHONPATH=$PWD
PY=.venv/bin/python
CKPT=${2:-${CKPT:-}}

run_train() {
  local extra=()
  [ -n "${LOAD_FROM:-}" ] && extra+=("load_from=$LOAD_FROM")
  [ -n "${NUM_WORKERS:-}" ] && extra+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                       "val_dataloader.num_workers=$NUM_WORKERS")
  [ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")
  local args=()
  [ ${#extra[@]} -gt 0 ] && args+=(--cfg-options "${extra[@]}")
  bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$WORK_DIR" \
    ${args[@]+"${args[@]}"}
}

run_test() {
  : "${CKPT:?usage: run_dino_dpt.sh test <CKPT>  (or export CKPT=...)}"
  local extra=("test_evaluator.outfile_prefix=$PRED")
  [ -n "${NUM_WORKERS:-}" ] && extra+=("test_dataloader.num_workers=$NUM_WORKERS")
  [ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")
  bash tools/dist_test.sh "$CONFIG" "$CKPT" "$GPUS" \
    --cfg-options "${extra[@]}"
}

run_export() {
  $PY tools/export_submission.py --pred "$PRED" \
    --data-root "$DATA_ROOT" --out "$WORK_DIR/submission" \
    --format "${SUBMIT_FORMAT:-kaggle}" --max-instances "${MAX_INSTANCES:-100}"
  $PY tools/check_submission.py --csv "$WORK_DIR/submission/submission.csv" \
    --data-root "$DATA_ROOT" ${CHECK_DECODE:+--decode}
}

case "$CMD" in
  train)  run_train ;;
  test)   run_test ;;
  export) run_export ;;
  all)    run_test && run_export ;;
  *) echo "unknown command: $CMD (train|test|export|all)"; exit 1 ;;
esac
