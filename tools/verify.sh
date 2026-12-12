#!/bin/bash
# Whole-model numerical check of a release directory against a stored reference.
# usage: verify.sh <bin-dir> <label> [VAR=value ...]
#   reference: measurements/reference-b512.bin (3 x 12,000 tokens, regime b512)
#   e.g. GGML_VK_DISABLE_X5_RMS_SCALE=1 ./verify.sh releases/v0.13 off-rms-scale
# Retries when the GPU is busy (guard exit 9).
set -u
root="${X5_ROOT:-$HOME/opt/x5-engine}"
model="${X5_MODEL:-$HOME/models/qwen4-35b-a3b-gsqrco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
ref="${X5_REF:-$root/measurements/reference-b512.bin}"
bin="$1"; label="$2"; shift 2
export LLAMA_X5_HEAD_EXACT=1 X5_CTX=12288
mkdir -p "$root/measurements"
for _ in $(seq 1 60); do
  env LD_LIBRARY_PATH="$bin:$root/mesa/lib" VK_DRIVER_FILES="$root/mesa/radeon_x5.json" "$@" \
    "$root/tools/guard.sh" "$label" "$root/tools/engine_eval" "$model" \
    "$root/measurements/check-$label.bin" b512 12000 \
    "$root/texts/it.txt" "$root/texts/cpp.txt" "$root/texts/en.txt" \
    > "$root/measurements/check-$label.log" 2>&1
  rc=$?
  [ "$rc" -ne 9 ] && break
  sleep 10
done
echo "$label rc=$rc: $(grep '^regime' "$root/measurements/check-$label.log") $(grep -iE 'error|amdgpu|BO_VA' "$root/measurements/check-$label.log" | head -2)"
python3 -I "$root/tools/compare.py" "$ref" "$root/measurements/check-$label.bin"
