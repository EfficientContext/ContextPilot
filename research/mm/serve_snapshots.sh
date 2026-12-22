#!/bin/bash
# vLLM with periodic Reader B snapshots. $1 = snapshot interval in tokens (multiple of 832).
# States are only written at the end of a prefill step, so the step size is set to the same number.
/root/vllm/bin/vllm serve Qwen/Qwen3.8-27B-FP8 --host 0.0.0.0 --port 8000 --max-model-len 65536 \
  --gpu-memory-utilization 0.92 --max-num-seqs 128 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --enable-prompt-tokens-details --kv-offloading-backend native --kv-offloading-size 28 \
  --max-num-batched-tokens $1 --prefix-cache-retention-interval $1 > /root/vllm-serve-snap$1.log 2>&1
