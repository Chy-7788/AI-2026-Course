#!/usr/bin/env bash
# v8：v7 + 2048 分辨率（两阶段训练）
#   S0: 仅 RGB，冻结主干和 DPT，只训新加的检测头/neck/掩码头（4 epoch）
#   S1: 接入深度双流，解冻全部权重（backbone 低学习率），24 epoch
#
#   bash configs/component/run_dino_dpt_v8.sh all    # 两阶段训练 + test（不含 export）
#   bash configs/component/run_dino_dpt_v8.sh s0 / s1 / test / export / smoke
#
# Env: GPUS DATA_ROOT S0_EPOCHS(4) S1_EPOCHS(24) MILESTONES SKIP_S0 LOAD_FROM
#      EXTRA_CFG NUM_WORKERS CUDNN_BENCH PRED OUT SUBMIT_FORMAT MAX_INSTANCES
#      SUBMIT_SCORE_THR CHECK_DECODE DRY_RUN SMOKE_BATCH SMOKE_SIZE SMOKE_CPU
#      BACKBONE_LR_MULT(0.05)
set -euo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-all}
STAGE_CKPT=${2:-}
RGB_CONFIG=${RGB_CONFIG:-configs/component/dino_dpt_vitb14_v8_component.py}
DEPTH_CONFIG=${DEPTH_CONFIG:-configs/component/dino_dpt_vitb14_depth_v8_component.py}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_v8_rgb_s0}
S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_v8_depth_s1}
S0_EPOCHS=${S0_EPOCHS:-4}
S1_EPOCHS=${S1_EPOCHS:-24}
S0_BS=${S0_BS:-2}
# S0 warmup：默认约等于 1 个 epoch 的步数（上限 1000），可用 S0_WARMUP 覆盖
_S0_ITERS=$(( 14432 / (${NNODES:-1} * ${GPUS:-8} * S0_BS) ))
S0_WARMUP=${S0_WARMUP:-$_S0_ITERS}
[ "$S0_WARMUP" -gt 1000 ] && S0_WARMUP=1000
S1_BS=${S1_BS:-2}
SKIP_S0=${SKIP_S0:-0}
BACKBONE_LR_MULT=${BACKBONE_LR_MULT:-0.05}
PRED=${PRED:-$S1_DIR/pred/test}
OUT=${OUT:-$S1_DIR/pred/submission}

# 多机：NNODES/NODE_RANK/MASTER_ADDR/PORT 会自动传给 tools/dist_train.sh
echo "[dist] nnodes=${NNODES:-1} gpus/node=${GPUS:-8} master=${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-${PORT:-29500}} rdzv=${RDZV_ID:-mmdet_train}"


export PYTHONPATH=$PWD
export PATCH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

extra=()
[ -n "${EXTRA_CFG:-}" ] && extra=(${EXTRA_CFG})
[ -n "${NUM_WORKERS:-}" ] && extra+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                     "val_dataloader.num_workers=$NUM_WORKERS")
[ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")

latest_ckpt() { ls -1t "$1"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true; }

do_s0() {
  echo "=========== [S0] RGB only | backbone+DPT frozen | ${S0_EPOCHS} epochs | warmup ${S0_WARMUP} iters -> $S0_DIR ==========="
  run bash tools/dist_train_multi.sh "$RGB_CONFIG" "$GPUS" --work-dir "$S0_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$S0_EPOCHS" "train_cfg.val_interval=1" \
      "param_scheduler.0.end=$S0_WARMUP" \
      "param_scheduler.1.end=$S0_EPOCHS" \
      "param_scheduler.1.milestones=[$((S0_EPOCHS - 1))]" \
      "model.backbone.frozen=True" "model.backbone.unfreeze_last=0" \
      "model.dpt.frozen=True" "train_dataloader.batch_size=$S0_BS" \
      ${extra[@]+"${extra[@]}"}
}

do_s1() {
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  [ -z "$ckpt" ] && ckpt=$(latest_ckpt "$S0_DIR")
  [ -z "$ckpt" ] && [ -f "$S0_DIR/last_checkpoint" ] && ckpt=$(cat "$S0_DIR/last_checkpoint")
  [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ] && ckpt="$S0_DIR/best_coco_segm_mAP_s_epoch_${S0_EPOCHS}.pth"
  if [ -z "$ckpt" ] || { [ ! -f "$ckpt" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
    echo "!! no S0 checkpoint under $S0_DIR" >&2; exit 1
  fi
  echo "=========== [S1] RGB-D | all unfrozen (backbone lr x${BACKBONE_LR_MULT}) | ${S1_EPOCHS} epochs -> $S1_DIR ==========="
  run bash tools/dist_train_multi.sh "$DEPTH_CONFIG" "$GPUS" --work-dir "$S1_DIR" \
    --cfg-options \
      "load_from=$ckpt" \
      "train_cfg.max_epochs=$S1_EPOCHS" \
      "param_scheduler.1.end=$S1_EPOCHS" \
      "param_scheduler.1.milestones=${MILESTONES:-[16,22]}" \
      "model.backbone.frozen=False" "model.backbone.unfreeze_last=12" \
      "train_dataloader.batch_size=$S1_BS" \
      "model.dpt.frozen=False" \
      "optim_wrapper.paramwise_cfg.custom_keys.backbone.lr_mult=$BACKBONE_LR_MULT" \
      ${extra[@]+"${extra[@]}"}
}

do_test() {
  local ckpt=${STAGE_CKPT:-${LOAD_FROM:-}}
  [ -z "$ckpt" ] && ckpt=$(latest_ckpt "$S1_DIR")
  [ -z "$ckpt" ] && [ -f "$S1_DIR/last_checkpoint" ] && ckpt=$(cat "$S1_DIR/last_checkpoint")
  [ -z "$ckpt" ] && [ "${DRY_RUN:-0}" = "1" ] && ckpt="$S1_DIR/best_coco_segm_mAP_s_epoch_${S1_EPOCHS}.pth"
  echo "=========== [test] $ckpt ==========="
  run bash tools/dist_test_multi.sh "$DEPTH_CONFIG" "$ckpt" "$GPUS" \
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

do_all() {
  # 清理上一次的完成标记（各节点几乎同时执行）
  mkdir -p "$S1_DIR" 2>/dev/null || true
  rm -f "$S1_DIR/.test_done" 2>/dev/null || true

  [ "$SKIP_S0" = "1" ] || do_s0
  do_s1

  if [ "${NNODES:-1}" -le 1 ]; then
    do_test
    return
  fi

  local lock="$S1_DIR/.test_export.lock"
  local done="$S1_DIR/.test_done"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[all] (dry-run) 多机：test 由抢到锁的节点执行"
    do_test
    return
  fi
  if mkdir "$lock" 2>/dev/null; then
    echo "[all] 本节点负责 test"
    do_test && touch "$done"
    rm -rf "$lock"
  else
    echo "[all] 另一节点负责 test，本节点等待完成..."
    for _ in $(seq 1 180); do
      [ -f "$done" ] && break
      sleep 10
    done
    if [ -f "$done" ]; then
      echo "[all] test 已完成"
    else
      echo "[all] 等待超时；稍后可在任一节点手动执行 test" >&2
    fi
  fi
}

case "$CMD" in
  smoke)
    run $PY tools/smoke_dino_dpt.py --config "$RGB_CONFIG" --channels 3 \
      --batch "${SMOKE_BATCH:-1}" --size "${SMOKE_SIZE:-1024}" ${SMOKE_CPU:+--cpu}
    ;;
  s0) do_s0 ;;
  s1) do_s1 ;;
  test) do_test ;;
  export) do_export ;;
  all) do_all ;;
  *) echo "unknown command: $CMD (smoke|s0|s1|test|export|all)" >&2; exit 1 ;;
esac
