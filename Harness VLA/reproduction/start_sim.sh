#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export LIBERO_TYPE=pro
export LIBERO_CONFIG_PATH="$here/.sim-config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/rsivla-numba"
cd "$here/../RPent"
exec "$here/.venv/bin/python" -u "$here/run_sim.py" \
  --host 127.0.0.1 --port "${ENV_PORT:-18431}" --transport http \
  --render-gpu "${SIM_GPU:-3}" --suite "${SUITE:-libero_object_swap}" \
  --task "${TASK:-0}" --seed "${SEED:-1}" --max-episode-steps "${MAX_STEPS:-10000}"
