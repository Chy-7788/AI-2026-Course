#!/usr/bin/env bash
# RGB-D (dual-stream DINOv2) 全流程：S0 -> S1 -> test -> 导出提交
#
#   bash configs/component/run_s0_s1_depth.sh          # 只做接力训练（S0 4ep -> S1 24ep）
#   bash configs/component/run_s0_s1_depth.sh all      # 接力 + test + 导出 + 自检
#   SKIP_S0=1 bash ... all                             # 直接用已有的 S0 best 接 S1
#   DRY_RUN=1 bash ... all                             # 只打印命令
#
# 输出目录（与 RGB 版完全分开）：
#   S0: /data/work/runs/dino_dpt_depth_s0
#   S1: /data/work/runs/dino_dpt_depth_s1
#   pred: <S1>/pred/test   submission: <S1>/pred/submission
#
# Env:
#   CONFIG GPUS DATA_ROOT S0_DIR S1_DIR S0_EPOCHS(4) S1_EPOCHS(24)
#   MILESTONES([16,22]) SKIP_S0(0) EXTRA_CFG NUM_WORKERS CUDNN_BENCH
#   PRED OUT SUBMIT_FORMAT(kaggle) MAX_INSTANCES(100) CHECK_DECODE DRY_RUN
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE=${1:-train}
CONFIG=${CONFIG:-configs/component/dino_dpt_vitb14_depth_component.py}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets/}
S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_depth_s0}
S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_depth_s1}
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

# ---------------------------------------------------------------- S0
if [ "$SKIP_S0" != "1" ]; then
  echo "=========== [S0] ViT frozen, ${S0_EPOCHS} epochs ==========="
  run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S0_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$S0_EPOCHS" \
      "train_cfg.val_interval=1" \
      "param_scheduler.1.end=$S0_EPOCHS" \
      "param_scheduler.1.milestones=[$((S0_EPOCHS - 1))]" \
      "model.backbone.frozen=True" \
      "model.backbone.unfreeze_last=0" \
      ${extra[@]+"${extra[@]}"}
fi

# ---------------------------------------------------------------- pick S0 best
CKPT=$(ls -1t "$S0_DIR"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
if [ -z "${CKPT:-}" ]; then
  if [ "${DRY_RUN:-0}" = "1" ]; then
    CKPT="$S0_DIR/best_coco_segm_mAP_s_epoch_${S0_EPOCHS}.pth"
    echo "[dry-run] S0 checkpoint not found, assume $CKPT"
  else
    echo "!! no S0 checkpoint found under $S0_DIR" >&2
    exit 1
  fi
fi
echo "=========== [handoff] $CKPT ==========="

# ---------------------------------------------------------------- S1
echo "=========== [S1] unfreeze last 4 blocks, ${S1_EPOCHS} epochs ==========="
run bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$S1_DIR" \
  --cfg-options \
    "load_from=$CKPT" \
    "train_cfg.max_epochs=$S1_EPOCHS" \
    "param_scheduler.1.end=$S1_EPOCHS" \
    "param_scheduler.1.milestones=${MILESTONES:-[16,22]}" \
    "model.backbone.frozen=False" \
    "model.backbone.unfreeze_last=4" \
    ${extra[@]+"${extra[@]}"}

if [ "$MODE" != "all" ]; then
  echo
  echo "S0+S1 done. 接着跑："
  echo "  bash configs/component/run_s0_s1_depth.sh all      # 或手动 test / export"
  exit 0
fi

# ---------------------------------------------------------------- test + export
CKPT1=$(ls -1t "$S1_DIR"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
if [ -z "${CKPT1:-}" ]; then
  CKPT1=$(cat "$S1_DIR/last_checkpoint" 2>/dev/null || true)
fi
if [ -z "${CKPT1:-}" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  echo "!! no S1 checkpoint found under $S1_DIR" >&2
  exit 1
fi
CKPT1=${CKPT1:-"$S1_DIR/best_coco_segm_mAP_s_epoch_${S1_EPOCHS}.pth"}

echo "=========== [test] $CKPT1 ==========="
run bash tools/dist_test.sh "$CONFIG" "$CKPT1" "$GPUS" \
  --cfg-options "test_evaluator.outfile_prefix=$PRED"

echo "=========== [export] ==========="
run $PY tools/export_submission.py --pred "$PRED" --data-root "$DATA_ROOT" \
  --out "$OUT" --format "${SUBMIT_FORMAT:-kaggle}" \
  --max-instances "${MAX_INSTANCES:-100}"
run $PY tools/check_submission.py --csv "$OUT/submission.csv" \
  --data-root "$DATA_ROOT" ${CHECK_DECODE:+--decode}

echo
echo "提交文件：$OUT/submission.csv"
