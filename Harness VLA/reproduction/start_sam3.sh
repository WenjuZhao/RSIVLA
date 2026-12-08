#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-/disk1/wjzh/LLMDM/models/sam3/sam3.pt}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TMPDIR:-/tmp}/rsivla-sam3-triton}"
cd "$here/../RPent"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$here/.venv-sam3/bin/python" -u "$here/ondemand_sam3.py" \
  --host 127.0.0.1 --port "${SAM3_PORT:-18814}" --transport http \
  --cuda-device "${SAM3_GPU:-3}"
