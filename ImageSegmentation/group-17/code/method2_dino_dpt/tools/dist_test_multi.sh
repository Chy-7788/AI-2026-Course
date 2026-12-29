#!/usr/bin/env bash
# 多机测试启动器（与 dist_train_multi.sh 同一套环境变量）
#   NNODES=2 MASTER_ADDR=10.0.0.5 bash tools/dist_test_multi.sh CONFIG CKPT GPUS [args...]
set -euo pipefail

CONFIG=${1:?usage: dist_test_multi.sh CONFIG CKPT GPUS [args...]}
CKPT=${2:?checkpoint required}
GPUS=${3:-${NUM_GPUS:-8}}
shift 3 || true

NNODES=${NNODES:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-${PORT:-29500}}
RDZV_ID=${RDZV_ID:-mmdet_test}

if [ "$NNODES" -gt 1 ]; then
  LAUNCH=(--nnodes="$NNODES" --nproc_per_node="$GPUS"
          --rdzv_backend=c10d
          --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}"
          --rdzv_id="$RDZV_ID")
else
  LAUNCH=(--standalone --nproc_per_node="$GPUS")
fi
echo "[launch] nnodes=$NNODES gpus/node=$GPUS master=${MASTER_ADDR}:${MASTER_PORT} rdzv=$RDZV_ID"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR/..:${PYTHONPATH:-}"
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  if [ -x "$SCRIPT_DIR/../.venv/bin/python" ]; then
    PY="$SCRIPT_DIR/../.venv/bin/python"
  else
    PY=python
  fi
fi
exec "$PY" -m torch.distributed.run "${LAUNCH[@]}" \
  "$SCRIPT_DIR/test.py" "$CONFIG" "$CKPT" --launcher pytorch "$@"
