#!/usr/bin/env bash
# =============================================================================
# 多机训练启动器（c10d rendezvous，每台机跑同一条命令）
# =============================================================================
#   NNODES=2 MASTER_ADDR=10.0.0.5 MASTER_PORT=29500 \
#     bash tools/dist_train_multi.sh CONFIG GPUS [额外参数...]
#
# Env:
#   NNODES       节点数（默认 1）
#   MASTER_ADDR  rank0 的 IP（默认 127.0.0.1）
#   MASTER_PORT  rendezvous 端口（默认 29500，兼容 PORT）
#   RDZV_ID      rendezvous id（默认 mmdet_train）
#   GPUS         每台机的卡数（第二个参数，也可用 NUM_GPUS）
# =============================================================================
set -euo pipefail

CONFIG=${1:?usage: dist_train_multi.sh CONFIG GPUS [args...]}
GPUS=${2:-${NUM_GPUS:-8}}
shift 2 || true

NNODES=${NNODES:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-${PORT:-29500}}
RDZV_ID=${RDZV_ID:-mmdet_train}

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
  "$SCRIPT_DIR/train.py" "$CONFIG" --launcher pytorch "$@"
