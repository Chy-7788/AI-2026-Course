#!/usr/bin/env bash
# 跨节点 NCCL 带宽测试（与 dist_train_multi.sh 同一套环境变量）
#   NNODES=3 bash tools/dist_bench_nccl.sh 8
set -euo pipefail
GPUS=${1:-${NUM_GPUS:-8}}
NNODES=${NNODES:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-${PORT:-29500}}
RDZV_ID=${RDZV_ID:-nccl_bench}
if [ "$NNODES" -gt 1 ]; then
  LAUNCH=(--nnodes="$NNODES" --nproc_per_node="$GPUS" --rdzv_backend=c10d
          --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" --rdzv_id="$RDZV_ID")
else
  LAUNCH=(--standalone --nproc_per_node="$GPUS")
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY=${PYTHON:-$SCRIPT_DIR/../.venv/bin/python}
echo "[bench] nnodes=$NNODES gpus=$GPUS master=${MASTER_ADDR}:${MASTER_PORT}"
exec "$PY" -m torch.distributed.run "${LAUNCH[@]}" "$SCRIPT_DIR/nccl_bench.py"
