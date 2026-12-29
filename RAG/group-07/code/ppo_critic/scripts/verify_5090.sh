#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PPO_VENV_DIR="${PPO_VENV_DIR:-$PWD/.venv-ppo5090}"
source "$PPO_VENV_DIR/bin/activate"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
mkdir -p artifacts
python -m pip check
python -m pip freeze > artifacts/linux5090-pip-freeze.txt
python scripts/preflight.py --gpu --profile blackwell --output artifacts/linux5090-preflight.json
python scripts/smoke_ppo.py
python scripts/probe_8b_models.py --output "${PROBE_OUTPUT:-artifacts/real-8b-probe.json}"
echo 'Runtime checks passed. Real Qwen-linked PPO and final task evaluation remain separate.'
