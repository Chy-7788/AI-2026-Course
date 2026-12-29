#!/usr/bin/env bash
# ============================================================================
# 扫描 mask_thr_binary（掩码二值化阈值），在本地 test GT 上评估 Mask AP
# ============================================================================
#   bash configs/component/run_thr_sweep.sh                 # 默认 v5 + 0.3/0.4/0.5
#   bash configs/component/run_thr_sweep.sh CONFIG CKPT "0.35 0.4 0.45"
#   THRS="0.3 0.5" GPUS=1 bash ...                          # 只用 1 张卡
#
# Env: THRS(0.3 0.4 0.5) GPUS(8) DATA_ROOT OUT GT DRY_RUN
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG=${1:-configs/component/dino_dpt_vitb14_depth_v5_component.py}
CKPT=${2:-}
THRS=${3:-${THRS:-"0.3 0.4 0.5"}}
GPUS=${GPUS:-8}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}
GT=${GT:-$DATA_ROOT/annotations/test_gt.json}
OUT=${OUT:-/data/work/runs/thr_sweep_v5}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python
mkdir -p "$OUT"

if [ -z "$CKPT" ]; then
  CKPT=$(ls -1t /data/work/runs/dino_dpt_v5_depth_s1/best_coco_segm_mAP_s_epoch_*.pth 2>/dev/null | head -1 || true)
fi
if [ -z "$CKPT" ] || { [ ! -f "$CKPT" ] && [ "${DRY_RUN:-0}" != "1" ]; }; then
  echo "!! checkpoint not found: '$CKPT' (pass it as arg 2)" >&2; exit 1
fi
echo "config: $CONFIG"
echo "ckpt  : $CKPT"
echo "thrs  : $THRS"
echo "gt    : $GT"
echo "out   : $OUT"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

for T in $THRS; do
  LOG="$OUT/thr_${T}.log"
  echo "=========== thr=$T ==========="
  CMD=(bash tools/dist_test.sh "$CONFIG" "$CKPT" "$GPUS"
       --work-dir "$OUT/log_${T}"
       --cfg-options
       "model.test_cfg.mask_thr_binary=$T"
       "test_evaluator.ann_file=$GT"
       "test_evaluator.format_only=False"
       "test_evaluator.outfile_prefix=$OUT/pred_${T}")
  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '+ %s\n' "${CMD[*]}"
  else
    "${CMD[@]}" 2>&1 | tee "$LOG" | grep -E "segm_mAP_copypaste|bbox_mAP_copypaste" || true
  fi
done

if [ "${DRY_RUN:-0}" != "1" ]; then
  echo
  echo "================ 汇总（test GT，Mask AP）================"
  THRS="$THRS" OUT="$OUT" $PY - <<'PYEOF'
import os, re
out = os.environ['OUT']
rows = []
for t in os.environ['THRS'].split():
    p = os.path.join(out, f'thr_{t}.log')
    if not os.path.exists(p):
        continue
    txt = open(p).read()
    m = re.findall(r'segm_mAP_copypaste:\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', txt)
    if m:
        rows.append((t, *map(float, m[-1])))
print(f'{"thr":>6} {"AP":>7} {"AP50":>7} {"AP75":>7} {"APs":>7} {"APm":>7} {"APl":>7}')
for r in rows:
    print(f'{r[0]:>6} {r[1]:7.3f} {r[2]:7.3f} {r[3]:7.3f} {r[4]:7.3f} {r[5]:7.3f} {r[6]:7.3f}')
if len(rows) >= 2:
    best = max(rows, key=lambda x: x[4])
    print(f'\n按 APs 最优: thr={best[0]} (APs={best[4]:.3f})')
PYEOF
fi
