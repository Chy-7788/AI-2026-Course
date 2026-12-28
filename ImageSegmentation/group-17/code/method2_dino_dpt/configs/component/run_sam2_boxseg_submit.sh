#!/usr/bin/env bash
# =============================================================================
# 检测结果 json -> SAM2 掩码 -> 提交 CSV，并对比两边的 test 指标
# =============================================================================
#   bash configs/component/run_sam2_boxseg_submit.sh                # 全流程：SAM→导出→校验→对比
#   bash .../run_sam2_boxseg_submit.sh eval                         # 只评测（基线 vs SAM）
#   bash .../run_sam2_boxseg_submit.sh sam  [RUN_OR_JSON] [CKPT]    # 只跑 SAM 推理
#   bash .../run_sam2_boxseg_submit.sh export                       # 只导出并校验 CSV
#
# RUN_OR_JSON 可以是：run 目录 / pred 前缀 / 完整 json（自动解析）
# Env: OUT SIZE(1024) LIMIT MAX_INSTANCES SCORE_THR DATA_ROOT GT
#      SAM_CFG SAM_BASE PROMPT_BATCH DRY_RUN
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."

CMD=${1:-all}
[ "$#" -gt 0 ] && shift || true

PRED=${1:-${PRED:-/data/work/runs/dino_dpt_v5_depth_s1/pred/test.segm.json}}
CKPT=${2:-${CKPT:-/data/work/runs/sam2_ft/best_iou.pth}}
SIZE=${SIZE:-1024}
OUT=${OUT:-/data/work/runs/submit_sam}
MAX_INSTANCES=${MAX_INSTANCES:-100}
DATA_ROOT=${DATA_ROOT:-/data/work/img_seg_datasets}
GT=${GT:-$DATA_ROOT/annotations/test_gt.json}
SAM_CFG=${SAM_CFG:-configs/sam2.1/sam2.1_hiera_b+.yaml}
SAM_BASE=${SAM_BASE:-ckpts/sam2.1_hiera_base_plus.pt}
SAM_JSON=$OUT/pred/test.segm.json
GPUS=${GPUS:-1}
AMP=${AMP:-1}

export PYTHONPATH=$PWD
export PATH=$PWD/.venv/bin:$PATH
PY=.venv/bin/python
mkdir -p "$OUT"

run() { if [ "${DRY_RUN:-0}" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

resolve_pred() {
  local p=${PRED:-}
  if [ -d "$p" ]; then
    if   [ -f "$p/pred/test.segm.json" ]; then p="$p/pred/test.segm.json"
    elif [ -f "$p/test.segm.json" ];      then p="$p/test.segm.json"
    else
      local c; c=$(ls -1t "$p"/pred_*.segm.json "$p"/test.segm.json 2>/dev/null | head -1 || true)
      [ -n "$c" ] && p="$c"
    fi
  elif [ ! -f "$p" ] && [ -f "$p.segm.json" ]; then
    p="$p.segm.json"
  fi
  PRED="$p"
}

do_sam() {
  resolve_pred
  if [ ! -f "$PRED" ]; then echo "!! 检测结果不存在: $PRED" >&2; exit 1; fi
  if [ ! -f "$CKPT" ]; then echo "!! SAM 权重不存在: $CKPT" >&2; exit 1; fi
  echo "=========== [SAM] box-prompted masks ==========="
  echo "det : $PRED"
  echo "sam : $CKPT ($SAM_CFG, size $SIZE)"
  local amp=""
  [ "$AMP" = "1" ] && amp="--amp"
  if [ "$GPUS" -gt 1 ]; then
    echo "  gpus: $GPUS (torchrun sharding)"
    run .venv/bin/torchrun --nproc_per_node="$GPUS" --master_port=29595 \
      tools/sam2_boxseg.py \
      --pred "$PRED" --data-root "$DATA_ROOT" --img-prefix rgb/test \
      --sam-config "$SAM_CFG" --sam-base-ckpt "$SAM_BASE" \
      --sam-ckpt "$CKPT" --size "$SIZE" --out "$OUT/pred/test" \
      --prompt-batch "${PROMPT_BATCH:-16}" --limit "${LIMIT:-0}" $amp
    echo "=========== [merge] rank shards ==========="
    run $PY - "$OUT/pred/test" <<'PYEOF'
import glob, json, os, sys
base = sys.argv[1]
parts = sorted(glob.glob(base + '.rank*.segm.json'))
if not parts:
    raise SystemExit(f'no shards found for {base}')
out = []
for p in parts:
    with open(p) as f:
        out.extend(json.load(f))
dst = base + '.segm.json'
with open(dst, 'w') as f:
    json.dump(out, f)
for p in parts:
    os.remove(p)
print(f'[merge] {len(parts)} shards -> {len(out)} instances -> {dst}')
PYEOF
  else
    echo "  gpus: 1"
    run $PY tools/sam2_boxseg.py \
      --pred "$PRED" --data-root "$DATA_ROOT" --img-prefix rgb/test \
      --sam-config "$SAM_CFG" --sam-base-ckpt "$SAM_BASE" \
      --sam-ckpt "$CKPT" --size "$SIZE" --out "$OUT/pred/test" \
      --prompt-batch "${PROMPT_BATCH:-16}" --limit "${LIMIT:-0}" $amp
  fi
}

do_eval() {
  resolve_pred
  echo
  echo "=========== [eval] 基线（检测模型自己的掩码）==========="
  if [ "${LIMIT:-0}" != "0" ] && [ -f "$SAM_JSON" ]; then
    run $PY tools/eval_pred.py --pred "$PRED" --gt "$GT" --img-ids-from "$SAM_JSON"
  else
    run $PY tools/eval_pred.py --pred "$PRED" --gt "$GT"
  fi

  if [ ! -f "$SAM_JSON" ]; then
    echo "!! 还没有 SAM 输出: $SAM_JSON（先跑 sam）" >&2; return 0
  fi
  echo
  echo "=========== [eval] SAM 处理后 ==========="
  run $PY tools/eval_pred.py --pred "$SAM_JSON" --gt "$GT"
}

do_export() {
  echo
  echo "=========== [export] submission ==========="
  run $PY tools/export_submission.py --pred "$OUT/pred/test" \
    --data-root "$DATA_ROOT" --out "$OUT" --format kaggle \
    --max-instances "$MAX_INSTANCES" --score-thr "${SCORE_THR:-0.0}"
  run $PY tools/check_submission.py --csv "$OUT/submission.csv" \
    --data-root "$DATA_ROOT"
  echo "提交文件: $OUT/submission.csv"
}

case "$CMD" in
  all)    do_sam; do_eval; do_export;;
  sam)    do_sam;;
  eval|compare) do_eval;;
  export) do_export;;
  *) echo "unknown command: $CMD (all|sam|eval|export)" >&2; exit 1;;
esac
