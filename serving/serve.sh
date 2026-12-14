#!/usr/bin/env bash
# Single-worker Qwen server for the selector and document reuse examples.
set -euo pipefail
export SGLANG_FLASHMEM_CACHE_SIZE_GB=${SGLANG_FLASHMEM_CACHE_SIZE_GB:-1}
exec python -m sglang.launch_server \
    --model-path "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --served-model-name "${MODEL_NAME:-flashmem}" \
    --host 127.0.0.1 --port "${PORT:-30014}" \
    --tp-size 1 --dtype bfloat16 --attention-backend triton --page-size 1 \
    --max-running-requests 1 --max-total-tokens 16000 --schedule-policy fcfs \
    --chunked-prefill-size -1 --disable-overlap-schedule --disable-cuda-graph \
    --enable-hierarchical-cache --hicache-ratio 2 --hicache-io-backend kernel \
    --hicache-write-policy write_back --disable-hicache-numa-detect
