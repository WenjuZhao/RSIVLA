#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python_bin="${VLA_PYTHON:-/home/wjzh/project/VLA_Tra/.venvs/hime-pi05/bin/python}"
read -r checksum _ < <(sha256sum "$here/requirements-vla.txt")
packages="$here/.vla-runtime/packages-$checksum"
if [[ ! -f "$packages/.ready" ]]; then
  bash "$here/setup_vla.sh"
fi
export PYTHONPATH="$packages${PYTHONPATH:+:$PYTHONPATH}"
export OPENPI_DATA_HOME="$here/.vla-runtime/openpi"
export HF_HUB_OFFLINE=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUDA_VISIBLE_DEVICES="${VLA_GPU:-1}"
checkpoint="${PI05_CHECKPOINT_PATH:-/disk1/wjzh/LLMDM/models/RLinf-Pi05-LIBERO-130-fullshot-SFT}"
cd "$here/../RPent"
entry=(-m robots.libero.vla_server)
if [[ ${RPENT_PLANNER:-} == qwen ]]; then
  entry=("$here/run_vla_ondemand.py")
fi
exec "$python_bin" -u "${entry[@]}" \
  --host 127.0.0.1 --port "${VLA_PORT:-18220}" --transport http --model-path "$checkpoint"
