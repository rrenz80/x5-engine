#!/bin/bash
# Build the engine. Usage: build.sh [build-dir]   (default: build2)
set -u
src="${X5_SRC:-$HOME/opt/x5-engine/llama.cpp}"
build="${1:-build2}"
cd "$src" || exit 1
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  > "$build.cmake.log" 2>&1 || { tail -20 "$build.cmake.log"; exit 1; }
nice -n 15 cmake --build "$build" -j 8 --target llama-server llama-bench llama-perplexity \
  llama-batched-bench test-backend-ops llama-quantize > "$build.make.log" 2>&1
rc=$?
tail -3 "$build.make.log"
grep -E "error:|Error " "$build.make.log" | head -20
exit $rc
