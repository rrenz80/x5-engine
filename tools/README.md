# Tools

Reference scripts from the development machine. They encode the measurement
discipline used for every decision in this repository. Paths default to
`$HOME/opt/x5-engine` (`X5_ROOT`), the model to `$X5_MODEL`, the GPU to
`/sys/class/drm/card1/device` (`X5_CARD`); adjust as needed.

| file | purpose |
|---|---|
| `apply-patches.sh` | create branch `x5-engine` at the base commit and apply `patches/*.patch` with `git am` |
| `build.sh` | CMake configure + build of `llama-server`, `llama-bench`, `llama-perplexity`, `llama-batched-bench`, `test-backend-ops` |
| `guard.sh` | run a command only when the GPU is idle; exits 9 if Ollama, `llama-swap` or leftover GTT make the machine busy; logs driver errors that appear during the run |
| `run-with-mesa.sh` | run any command with the private Mesa ICD and library path |
| `bench.sh` | `llama-bench` with the exact production flags (`-fa on`, `q8_0` KV, `-b 2048 -ub 1024`, mmap/lazy load, embedding override); `X5_MESA=1` selects the private driver |
| `turns.py` | alternating on/off turns of `llama-bench`, prints median and max per series — the only reliable comparison on this GPU |
| `verify.sh` | whole-model numerical check of a release directory against a stored reference (3 × 12,000 tokens) |
| `compare.py` | compares two `engine_eval` outputs: NLL, perplexity, NLL delta ± stderr, top-1 agreement, KL, worst positions |
| `profile.py` | summarises a `GGML_VK_PERF_LOGGER=1` log: totals per block, per family, per dispatch |
| `engine_eval.cpp` | evaluates texts and records per-position distributions; regimes `1`, `bN` (N tokens per step) and `s` (simulated MTP drafts with rollback) |

Typical loop for a candidate change:

```bash
# 1. profile the current release
GGML_VK_PERF_LOGGER=1 tools/bench.sh releases/v0.13 -p 1024 -n 0 > perf.log
python3 tools/profile.py perf.log -1

# 2. paired speed test, feature off vs on
python3 tools/turns.py releases/v0.13 4 3 "-p 1024 -n 0" "on:" "off:GGML_VK_DISABLE_X5_RMS_SCALE=1"

# 3. correctness: byte identity first, otherwise NLL within error
tools/verify.sh releases/v0.13 candidate
tools/verify.sh releases/v0.13 candidate-off GGML_VK_DISABLE_X5_RMS_SCALE=1
cmp measurements/check-candidate.bin measurements/check-candidate-off.bin && echo identical
```

The 1% rule: a change enters only if paired `llama-bench` shows at least 1%
on the whole block and the profile confirms the new dispatch replaced the old
ones. Everything below that is noise on this GPU.
