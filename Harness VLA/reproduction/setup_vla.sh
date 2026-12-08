#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python_bin="${VLA_PYTHON:-/home/wjzh/project/VLA_Tra/.venvs/hime-pi05/bin/python}"
tokenizer="${VLA_TOKENIZER:-/disk1/wjzh/LLMDM/models/openpi_tokenizer/big_vision/paligemma_tokenizer.model}"
runtime="$here/.vla-runtime"
[[ -x "$python_bin" && -r "$tokenizer" ]] || {
  echo "Set VLA_PYTHON to the local hime-pi05 Python and VLA_TOKENIZER to paligemma_tokenizer.model." >&2
  exit 1
}
mkdir -p "$runtime/openpi/big_vision"
if ! cmp -s "$tokenizer" "$runtime/openpi/big_vision/paligemma_tokenizer.model"; then
  cp "$tokenizer" "$runtime/openpi/big_vision/paligemma_tokenizer.model"
fi
read -r checksum _ < <(sha256sum "$here/requirements-vla.txt")
packages="$runtime/packages-$checksum"
if [[ ! -f "$packages/.ready" ]]; then
  mkdir -p "$packages"
  "$python_bin" -m pip install --disable-pip-version-check --upgrade --no-deps \
    --target "$packages" -r "$here/requirements-vla.txt"
  PYTHONPATH="$packages" JAX_PLATFORMS=cpu "$python_bin" -c \
    'from openpi.training import checkpoints; from rlinf.models.embodiment.openpi.openpi_action_model import OpenPi0ForRLActionPrediction'
  touch "$packages/.ready"
fi
