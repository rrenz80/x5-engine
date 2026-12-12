#!/bin/bash
# Run a command only when the GPU is idle. Exit code 9 means "skipped, GPU busy".
# Usage: guard.sh <label> <command...>
# It never kills anything and never touches services; it checks only at start.
set -u
label="$1"; shift
card="${X5_CARD:-/sys/class/drm/card1/device}"
gtt() { awk '{printf "%.2f", $1/1073741824}' "$card/mem_info_gtt_used"; }
busy() {
  [ "$(ollama ps 2>/dev/null | tail -n +2 | wc -l)" != 0 ] && { echo "Ollama has a model loaded"; return 0; }
  curl -s -m 5 http://127.0.0.1:8300/running | grep -q '"model"' && { echo "llama-swap has a model loaded"; return 0; }
  awk '$1 > 1073741824 {exit 0} {exit 1}' "$card/mem_info_gtt_used" && { echo "GTT already used: $(gtt) GiB"; return 0; }
  return 1
}
if why=$(busy); then echo "SKIPPED ($label): $why"; exit 9; fi
start=$(date "+%Y-%m-%d %H:%M:%S")
echo "=== $label | start $start | GTT $(gtt) GiB | RAM avail $(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GiB"
"$@"
rc=$?
# wait for GTT to be released (max 60 s)
for _ in $(seq 1 60); do awk '$1 < 1073741824 {exit 0} {exit 1}' "$card/mem_info_gtt_used" && break; sleep 1; done
echo "=== $label | end rc=$rc | GTT $(gtt) GiB"
journalctl -k --since "$start" --no-pager -o cat 2>/dev/null | grep -iE "amdgpu|BO_VA|hung|lockup|ring|oom" | head -5
exit $rc
