#!/usr/bin/env bash
set -euo pipefail
runtime="${QWEN_RUNTIME:-/disk1/wjzh/LLMDM/runtimes/qwen38-vllm0191}"
uv="${UV_BIN:-/home/wjzh/project/VLA_Tra/.runtime/hime-tools/bin/uv}"
base_python="${QWEN_BASE_PYTHON:-/home/wjzh/project/VLA_Tra/.venvs/motionvla-pi0/bin/python}"
mkdir -p "$runtime"
if [[ ! -x "$runtime/bin/python" ]]; then
    "$uv" venv --python "$base_python" "$runtime"
fi
"$uv" --cache-dir "${TMPDIR:-/tmp}/rsivla-qwen-uv" pip install --python "$runtime/bin/python" \
    "vllm==0.19.1" "transformers==5.8.1"
