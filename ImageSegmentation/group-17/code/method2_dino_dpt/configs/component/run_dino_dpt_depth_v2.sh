#!/usr/bin/env bash
# RGB-D v2: dual-stream DINOv2 + Depth-Anything-V2 DPT head + 56x56 masks.
#
#   bash configs/component/run_dino_dpt_depth_v2.sh smoke        # 1 iter，看显存/速度
#   bash configs/component/run_dino_dpt_depth_v2.sh s0           # S0: ViT 冻结，4 epoch
#   bash configs/component/run_dino_dpt_depth_v2.sh s1 [CKPT]    # S1: 解冻后 4 块（默认接 S0 best）
#   bash configs/component/run_dino_dpt_depth_v2.sh all          # S0 -> S1 -> test -> 导出
#   bash configs/component/run_dino_dpt_depth_v2.sh test <CKPT>
#   bash configs/component/run_dino_dpt_depth_v2.sh export
#
# 输出目录（与 RGB / depth-v1 完全分开）：
#   /data/work/runs/dino_dpt_depth_v2_s0
#   /data/work/runs/dino_dpt_depth_v2_s1
#   <S1>/pred/test , <S1>/pred/submission
#
# Env: CONFIG GPUS DATA_ROOT S0_DIR S1_DIR S0_EPOCHS(4) S1_EPOCHS(24)
#      MILESTONES([16,22]) SKIP_S0 LOAD_FROM EXTRA_CFG NUM_WORKERS CUDNN_BENCH
#      PRED OUT SUBMIT_FORMAT MAX_INSTANCES SUBMIT_SCORE_THR CHECK_DECODE DRY_RUN SMOKE_BATCH SMOKE_SIZE SMOKE_CPU
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-all}
STAGE_CKPT=${2:-}
CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_depth_v2_component.py}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_depth_v2_s0}
S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_depth_v2_s1}
S0_EPOCHS=${S0_EPOCHS:-4}
S1_EPOCHS=${S1_EPOCHS:-24}
SKIP_S0=${SKIP_S0:-0}
PRED=${PRED:-$S1_DIR/pred/test}
OUT=${OUT:-$S1_DIR/pred/submission}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi
}

extra=()
if [ -n "${EXTRA_CFG:-}" ]; then
  extra=(${EXTRA_CFG})          # intentional word splitting
fi
[ -n "${NUM_WORKERS:-}" ] && extra+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                     "val_dataloader.num_workers=$NUM_WORKERS")
[ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")

latest_ckpt() {  # $1 = dir
  ls -1t "$1"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true
}

do_s0() {
  echo "=========== [S0] ViT frozen, ${S0_EPOCHS} epochs -> $S0_DIR ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S0_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$S0_EPOCHS" \
      "train_cfg.val_interval=1" \
      "param_scheduler.1.end=$S0_EPOCHS" \
      "param_scheduler.1.milestones=[$((S0_EPOCHS - 1))]" \
      "model.backbone.frozen=True" \
      "model.backbone.unfreeze_last=0" \
      ${extra[@]+"${extra[@]}"}
}

resolve_s1_ckpt() {  # prints checkpoint path
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  if [ -z "$ckpt" ]; then
    ckpt=$(latest_ckpt "$S0_DIR")
  fi
  if [ -z "$ckpt" ] && [ -f "$S0_DIR/last_checkpoint" ]; then
    ckpt=$(cat "$S0_DIR/last_checkpoint")
  fi
  if [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ]; then
    ckpt="$S0_DIR/best_coco_segm_mAP_s_epoch_${S0_EPOCHS}.pth"
  fi
  if [ -z "$ckpt" ] || { [ ! -f "$ckpt" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
    echo "!! no S0 checkpoint under $S0_DIR (use: s1 <CKPT>)" >&2
    exit 1
  fi
  printf '%s' "$ckpt"
}

do_s1() {
  local ckpt
  ckpt=$(resolve_s1_ckpt)
  echo "=========== [S1] from $ckpt, ${S1_EPOCHS} epochs -> $S1_DIR ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S1_DIR" \
    --cfg-options \
      "load_from=$ckpt" \
      "train_cfg.max_epochs=$S1_EPOCHS" \
      "param_scheduler.1.end=$S1_EPOCHS" \
      "param_scheduler.1.milestones=${MILESTONES:-[16,22]}" \
      "model.backbone.frozen=False" \
      "model.backbone.unfreeze_last=4" \
      ${extra[@]+"${extra[@]}"}
}

do_test() {
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  if [ -z "$ckpt" ]; then ckpt=$(latest_ckpt "$S1_DIR"); fi
  if [ -z "$ckpt" ] && [ -f "$S1_DIR/last_checkpoint" ]; then ckpt=$(cat "$S1_DIR/last_checkpoint"); fi
  if [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ]; then
    ckpt="$S1_DIR/best_coco_segm_mAP_s_epoch_${S1_EPOCHS}.pth"
  fi
  if [ -z "$ckpt" ]; then echo "!! no S1 checkpoint (use: test <CKPT>)" >&2; exit 1; fi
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
  s0) do_s0 ;;
  s1) do_s1 ;;
  test) do_test ;;
  export) do_export ;;
  all)
    [ "$SKIP_S0" = "1" ] || do_s0
    do_s1
    do_test
    do_export
    ;;
  *)
    echo "unknown command: $CMD (smoke|s0|s1|test|export|all)" >&2
    exit 1
    ;;
esac
