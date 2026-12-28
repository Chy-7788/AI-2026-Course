#!/usr/bin/env bash
# RGB-D (dual-stream DINOv2 + DPT) runner.
#
#   bash configs/component/run_dino_dpt_depth.sh smoke        # 1-step sanity (GPU, or SMOKE_CPU=1)
#   bash configs/component/run_dino_dpt_depth.sh train-s0     # ViT frozen, 4 epochs
#   bash configs/component/run_dino_dpt_depth.sh train-s1     # unfreeze last 4 blocks, 24 epochs
#   bash configs/component/run_dino_dpt_depth.sh test <CKPT>  # test split inference
#   bash configs/component/run_dino_dpt_depth.sh export       # submission csv + masks json
#
# Every output directory is depth-specific, so nothing collides with the RGB runs:
#   /data/work/runs/dino_dpt_depth_s0
#   /data/work/runs/dino_dpt_depth_s1
#
# Env overrides:
#   CONFIG GPUS DATA_ROOT S0_DIR S1_DIR S0_EPOCHS S1_EPOCHS
#   LOAD_FROM MAX_EPOCHS MILESTONES NUM_WORKERS CUDNN_BENCH EXTRA_CFG
#   SUBMIT_FORMAT(kaggle) MAX_INSTANCES(100) CHECK_DECODE DRY_RUN
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-smoke}
CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_depth_component.py}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_depth_s0}
S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_depth_s1}
S0_EPOCHS=${S0_EPOCHS:-4}
S1_EPOCHS=${S1_EPOCHS:-24}
DRY_RUN=${DRY_RUN:-0}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python

run() {
  if [ "${DRY_RUN}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi
}

common=()
if [ -n "${EXTRA_CFG:-}" ]; then
  # intentional word splitting: EXTRA_CFG holds several key=value pairs
  common+=(${EXTRA_CFG})
fi
[ -n "${NUM_WORKERS:-}" ] && common+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                       "val_dataloader.num_workers=$NUM_WORKERS")
[ -n "${CUDNN_BENCH:-}" ] && common+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")

train_stage() {  # $1 frozen, $2 unfreeze_last, $3 epochs, $4 work_dir, $5 milestones
  local opts=(
    "train_cfg.max_epochs=$3"
    "param_scheduler.1.end=$3"
    "param_scheduler.1.milestones=$5"
    "model.backbone.frozen=$1"
    "model.backbone.unfreeze_last=$2"
  )
  [ -n "${LOAD_FROM:-}" ] && opts+=("load_from=$LOAD_FROM")
  opts+=(${common[@]+"${common[@]}"})
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$4" \
    --cfg-options "${opts[@]}"
}

case "$CMD" in
  smoke)
    # one forward/backward with random 4-channel input, no dataset needed
    run $PY tools/smoke_dino_dpt.py --config "$CONFIG" --channels 4 \
      --batch "${SMOKE_BATCH:-1}" --size "${SMOKE_SIZE:-1024}" ${SMOKE_CPU:+--cpu}
    ;;
  train-s0)
    train_stage True 0 "$S0_EPOCHS" "$S0_DIR" "[$((S0_EPOCHS - 1))]"
    ;;
  train-s1)
    train_stage False 4 "$S1_EPOCHS" "$S1_DIR" "${MILESTONES:-[16,22]}"
    ;;
  test)
    : "${2:?usage: run_dino_dpt_depth.sh test <CKPT>  (or export CKPT=...)}"
    PRED=${PRED:-$S1_DIR/pred/test}
    run bash tools/dist_test.sh "$CONFIG" "$2" "$GPUS" \
      --cfg-options "test_evaluator.outfile_prefix=$PRED" \
      ${NUM_WORKERS:+"test_dataloader.num_workers=$NUM_WORKERS"}
    ;;
  export)
    PRED=${PRED:-$S1_DIR/pred/test}
    OUT=${OUT:-$(dirname "$PRED")/submission}
    run $PY tools/export_submission.py --pred "$PRED" --data-root "$DATA_ROOT" \
      --out "$OUT" --format "${SUBMIT_FORMAT:-kaggle}" \
      --max-instances "${MAX_INSTANCES:-100}"
    run $PY tools/check_submission.py --csv "$OUT/submission.csv" \
      --data-root "$DATA_ROOT" ${CHECK_DECODE:+--decode}
    ;;
  *)
    echo "unknown command: $CMD (smoke|train-s0|train-s1|test|export)" >&2
    exit 1
    ;;
esac
