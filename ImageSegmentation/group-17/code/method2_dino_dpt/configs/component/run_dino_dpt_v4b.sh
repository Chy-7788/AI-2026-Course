#!/usr/bin/env bash
# v4b: v4 (Dice+CE) at 1536 resolution (rgb / depth)
#
#   bash configs/component/run_dino_dpt_v4b.sh rgb   all      # 仅 RGB 版
#   bash configs/component/run_dino_dpt_v4b.sh depth all      # RGB-D 版
#   bash configs/component/run_dino_dpt_v4b.sh depth s0       # 只跑 S0
#   bash configs/component/run_dino_dpt_v4b.sh depth s1 [CKPT]
#   bash configs/component/run_dino_dpt_v4b.sh depth test <CKPT>
#   bash configs/component/run_dino_dpt_v4b.sh depth export
#   bash configs/component/run_dino_dpt_v4b.sh depth smoke
#
# 输出目录（与 v1/v2 完全分开）：
#   dino_dpt_v4b_rgb_s0 / _s1
#   dino_dpt_v4b_depth_s0 / _s1
#
# Env: GPUS DATA_ROOT S0_EPOCHS(4) S1_EPOCHS(24) MILESTONES SKIP_S0 LOAD_FROM
#      EXTRA_CFG NUM_WORKERS CUDNN_BENCH PRED OUT SUBMIT_FORMAT MAX_INSTANCES
#      SUBMIT_SCORE_THR CHECK_DECODE DRY_RUN SMOKE_BATCH SMOKE_SIZE SMOKE_CPU
set -euo pipefail
cd "$(dirname "$0")/../.."

VARIANT=${1:-depth}
CMD=${2:-all}
STAGE_CKPT=${3:-}
case "$VARIANT" in
  rgb)   CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_v4b_component.py}
         S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_v4b_rgb_s0}
         S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_v4b_rgb_s1} ;;
  depth) CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_depth_v4b_component.py}
         S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_v4b_depth_s0}
         S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_v4b_depth_s1} ;;
  *) echo "variant must be rgb|depth, got $VARIANT" >&2; exit 1 ;;
esac
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
S0_EPOCHS=${S0_EPOCHS:-4}
S1_EPOCHS=${S1_EPOCHS:-24}
SKIP_S0=${SKIP_S0:-0}
PRED=${PRED:-$S1_DIR/pred/test}
OUT=${OUT:-$S1_DIR/pred/submission}

export PYTHONPATH=$PWD
# 1536/bs2 下显存吃紧，开启可扩展内存池以消除碎片化 OOM
# 默认开启；想关掉就 PYTORCH_CUDA_ALLOC_CONF= 显式置空
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}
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

do_s0() {
  echo "=========== [${VARIANT^^} S0] ${S0_EPOCHS} epochs -> $S0_DIR ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S0_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$S0_EPOCHS" "train_cfg.val_interval=1" \
      "param_scheduler.1.end=$S0_EPOCHS" \
      "param_scheduler.1.milestones=[$((S0_EPOCHS - 1))]" \
      "model.backbone.frozen=True" "model.backbone.unfreeze_last=0" \
      ${extra[@]+"${extra[@]}"}
}

resolve_ckpt() {
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  [ -z "$ckpt" ] && ckpt=$(latest_ckpt "$1")
  [ -z "$ckpt" ] && [ -f "$1/last_checkpoint" ] && ckpt=$(cat "$1/last_checkpoint")
  [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ] && ckpt="$1/best_coco_segm_mAP_s_epoch_${S0_EPOCHS}.pth"
  if [ -z "$ckpt" ] || { [ ! -f "$ckpt" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
    echo "!! no checkpoint under $1" >&2; exit 1
  fi
  printf '%s' "$ckpt"
}

do_s1() {
  local ckpt; ckpt=$(resolve_ckpt "$S0_DIR")
  echo "=========== [${VARIANT^^} S1] from $ckpt, ${S1_EPOCHS} epochs -> $S1_DIR ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S1_DIR" \
    --cfg-options \
      "load_from=$ckpt" \
      "train_cfg.max_epochs=$S1_EPOCHS" \
      "param_scheduler.1.end=$S1_EPOCHS" \
      "param_scheduler.1.milestones=${MILESTONES:-[16,22]}" \
      "model.backbone.frozen=False" "model.backbone.unfreeze_last=4" \
      ${extra[@]+"${extra[@]}"}
}

do_test() {
  local ckpt; ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  [ -z "$ckpt" ] && ckpt=$(latest_ckpt "$S1_DIR")
  [ -z "$ckpt" ] && [ -f "$S1_DIR/last_checkpoint" ] && ckpt=$(cat "$S1_DIR/last_checkpoint")
  [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ] && ckpt="$S1_DIR/best_coco_segm_mAP_s_epoch_${S1_EPOCHS}.pth"
  echo "=========== [${VARIANT^^} test] $ckpt ==========="
  run bash tools/dist_test.sh "$CONFIG" "$ckpt" "$GPUS" \
    --cfg-options "test_evaluator.outfile_prefix=$PRED"
}

do_export() {
  echo "=========== [${VARIANT^^} export] ==========="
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
    ch=3; [ "$VARIANT" = "depth" ] && ch=4
    run $PY tools/smoke_dino_dpt.py --config "$CONFIG" --channels $ch \
      --batch "${SMOKE_BATCH:-1}" --size "${SMOKE_SIZE:-1024}" ${SMOKE_CPU:+--cpu}
    ;;
  s0) do_s0 ;;
  s1) do_s1 ;;
  test) do_test ;;
  export) do_export ;;
  all)
    [ "$SKIP_S0" = "1" ] || do_s0
    do_s1; do_test; do_export
    ;;
  *) echo "unknown command: $CMD (smoke|s0|s1|test|export|all)" >&2; exit 1 ;;
esac
