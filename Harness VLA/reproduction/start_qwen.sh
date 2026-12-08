#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
runtime="${QWEN_RUNTIME:-/disk1/wjzh/LLMDM/runtimes/qwen38-vllm0191}"
weights="${QWEN_CHECKPOINT:-/disk1/wjzh/LLMDM/models/Qwen3.8-27B}"
if [[ ! -x "$runtime/bin/vllm" ]]; then
    bash "$here/setup_qwen.sh"
fi
export CUDA_VISIBLE_DEVICES="${QWEN_GPU:-4}"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT="${QWEN_CACHE:-$runtime/cache}"
export FLASHINFER_WORKSPACE_BASE="$VLLM_CACHE_ROOT/flashinfer"
export TRITON_CACHE_DIR="$VLLM_CACHE_ROOT/triton"
exec "$runtime/bin/vllm" serve "$weights" \
    --served-model-name Qwen3.8-27B --host 127.0.0.1 --port "${QWEN_PORT:-18938}" \
    --dtype bfloat16 --gpu-memory-utilization "${QWEN_GPU_MEMORY_UTILIZATION:-0.90}" \
    --max-model-len "${QWEN_MAX_MODEL_LEN:-65536}" --max-num-seqs 1 \
    --max-num-batched-tokens 2048 --enforce-eager --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":8,"video":0}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
