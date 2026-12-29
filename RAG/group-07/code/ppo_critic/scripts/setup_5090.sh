#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Linux ]] || { echo 'Linux required.'; exit 1; }
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "Python 3.12 required"'
command -v nvidia-smi >/dev/null
nvidia-smi
df -h .
PPO_VENV_DIR="${PPO_VENV_DIR:-$PWD/.venv-ppo5090}"
mkdir -p "$(dirname "$PPO_VENV_DIR")"
"$PYTHON_BIN" -c 'import shutil,sys; assert shutil.disk_usage(sys.argv[1]).free > 25*1024**3, "Need >25 GiB free on the environment volume before a new installation"' "$(dirname "$PPO_VENV_DIR")"
EXPECTED=ca75f1edf3cb50343ed1c98605141c3e22075b5f
[[ "$(git -C vendor/LLaMA-Factory rev-parse HEAD)" == "$EXPECTED" ]]
git -C vendor/LLaMA-Factory diff --exit-code
# Keep the cloud image's Python/CUDA installation untouched.
"$PYTHON_BIN" -m venv "$PPO_VENV_DIR"
source "$PPO_VENV_DIR/bin/activate"
export PIP_NO_CACHE_DIR=1
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
python -m pip install 'pip==25.1.1' 'setuptools==80.9.0' 'wheel==0.45.1'
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c environment/constraints-ppo5090.txt -e './vendor/LLaMA-Factory[bitsandbytes]' tensorboard
python -m pip check
mkdir -p artifacts
python -m pip freeze > artifacts/linux5090-pip-freeze.txt
python scripts/preflight.py --gpu --profile blackwell --output artifacts/linux5090-preflight.json
python scripts/smoke_ppo.py
echo 'Environment smoke passed. Full Llama/RM and memory checks are still required.'
