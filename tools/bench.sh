#!/bin/bash
# llama-bench with the production flags.
# usage: bench.sh <release-dir> [extra llama-bench args]
# X5_MESA=1 selects the private Vulkan driver.
set -u
bin="$1"; shift
model="${X5_MODEL:-$HOME/models/qwen4-35b-a3b-gsqrco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
mesa="${X5_ROOT:-$HOME/opt/x5-engine}/mesa"
export LD_LIBRARY_PATH="$bin"
if [ -n "${X5_MESA:-}" ]; then
  export VK_DRIVER_FILES="$mesa/radeon_x5.json"
  export LD_LIBRARY_PATH="$bin:$mesa/lib"
fi
exec "$bin/llama-bench" -m "$model" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 \
  -lm mmap --lazy-mode on -ot per_layer_token_embd=CPU "$@"
