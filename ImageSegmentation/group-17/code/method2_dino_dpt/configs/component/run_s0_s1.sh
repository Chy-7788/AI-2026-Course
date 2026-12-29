#!/usr/bin/env bash
# Two-stage handoff: S0 (ViT frozen) -> pick best checkpoint -> S1 (unfreeze last 4 blocks).
#
#   bash configs/component/run_s0_s1.sh                 # S0 4 ep + S1 24 ep, 8 GPUs
#   S0_EPOCHS=2 S1_EPOCHS=12 GPUS=4 bash .../run_s0_s1.sh
#   SKIP_S0=1 S0_DIR=/data/work/runs/dino_dpt_s0 bash .../run_s0_s1.sh   # only S1
#   DRY_RUN=1 bash .../run_s0_s1.sh                     # print commands only
#
# Env:
#   GPUS(8) S0_EPOCHS(4) S1_EPOCHS(24) S0_DIR S1_DIR
#   S0_MILESTONES([S0_EPOCHS-1]) S1_MILESTONES([16,22])
#   EXTRA_CFG  extra --cfg-options pairs shared by both stages, e.g.
#              EXTRA_CFG="train_dataloader.dataset.ann_file=annotations/train_small.json"
set -euo pipefail
cd "$(dirname "$0")/../.."

GPUS=${GPUS:-8}
S0_EPOCHS=${S0_EPOCHS:-4}
S1_EPOCHS=${S1_EPOCHS:-24}
S0_DIR=${S0_DIR:-/data/work/runs/dino_dpt_s0}
S1_DIR=${S1_DIR:-/data/work/runs/dino_dpt_s1}
S0_CONFIG=${S0_CONFIG:-configs/component/dino_dpt_vitb14_component.py}
S1_CONFIG=${S1_CONFIG:-configs/component/dino_dpt_vitb14_s1_component.py}
S0_MILESTONES=${S0_MILESTONES:-"[$((S0_EPOCHS - 1))]"}
S1_MILESTONES=${S1_MILESTONES:-"[16,22]"}
SKIP_S0=${SKIP_S0:-0}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '+ %s\n' "$*"
  else
    "$@"
  fi
}

extra=()
if [ -n "${EXTRA_CFG:-}" ]; then
  # intentional word splitting: EXTRA_CFG holds several key=value pairs
  extra=(${EXTRA_CFG})
fi
[ -n "${NUM_WORKERS:-}" ] && extra+=("train_dataloader.num_workers=$NUM_WORKERS" \
                                     "val_dataloader.num_workers=$NUM_WORKERS")
[ -n "${CUDNN_BENCH:-}" ] && extra+=("env_cfg.cudnn_benchmark=$CUDNN_BENCH")

# ---------------------------------------------------------------- stage 0
if [ "$SKIP_S0" != "1" ]; then
  echo "=========== [S0] ViT frozen, ${S0_EPOCHS} epochs ==========="
  run bash tools/dist_train.sh "$S0_CONFIG" "$GPUS" --work-dir "$S0_DIR" \
    --cfg-options \
      "train_cfg.max_epochs=$S0_EPOCHS" \
      "train_cfg.val_interval=1" \
      "param_scheduler.1.end=$S0_EPOCHS" \
      "param_scheduler.1.milestones=$S0_MILESTONES" \
      "default_hooks.checkpoint.interval=1" \
      ${extra[@]+"${extra[@]}"}
fi

# ---------------------------------------------------------------- pick ckpt
CKPT=$(ls -1t "$S0_DIR"/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
if [ -z "$CKPT" ]; then
  CKPT=$(cat "$S0_DIR/last_checkpoint" 2>/dev/null || true)
fi
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  if [ "${DRY_RUN:-0}" = "1" ]; then
    CKPT="$S0_DIR/best_coco_segm_mAP_s_epoch_${S0_EPOCHS}.pth"
    echo "[dry-run] S0 checkpoint not found, assume $CKPT"
  else
    echo "!! no S0 checkpoint found under $S0_DIR" >&2
    exit 1
  fi
fi
echo "=========== [handoff] S0 checkpoint: $CKPT ==========="

# ---------------------------------------------------------------- stage 1
echo "=========== [S1] unfreeze last 4 blocks, ${S1_EPOCHS} epochs ==========="
run bash tools/dist_train.sh "$S1_CONFIG" "$GPUS" --work-dir "$S1_DIR" \
  --cfg-options \
    "load_from=$CKPT" \
    "train_cfg.max_epochs=$S1_EPOCHS" \
    "param_scheduler.1.end=$S1_EPOCHS" \
    "param_scheduler.1.milestones=$S1_MILESTONES" \
    ${extra[@]+"${extra[@]}"}

echo
echo "done. S1 checkpoints: $S1_DIR"
echo "test:  bash configs/component/run_dino_dpt.sh test \$(ls -1t $S1_DIR/best_coco_segm_mAP_s_epoch_*.pth | head -1)"
