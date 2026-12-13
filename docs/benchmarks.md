# Benchmarks

All numbers on one machine: Ryzen AI 9 HX 370, 64 GB DDR5-5600 dual channel,
Radeon 890M (gfx1150), Vulkan 1.4 via a private Mesa 26.2.4. Model
Qwen4-35B-A3B `IQ3_S`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024`,
`-ot per_layer_token_embd=CPU`, MTP + `ngram-mod` speculation with
`--spec-draft-n-max 1`.

## End-to-end server measurements

Same server flags as production, same prompts, one run per value, tokens per
second:

| | `b12977` (previous server) | upstream `7de1119` | v0.6 | v0.7 | v0.8 |
|---|---|---|---|---|---|
| prefill, 26,520-token prompt | 306 | 334 | 544 | **586** | 524 |
| prefill, 2,206-token prompt | 323 | 364 | 545 | **571** | 481 |
| decode, reasoning | 27.6 | 26.5 | 33.2 | 33.0 | 33.6 |
| decode, code | 29.9 | 28.9 | 36.7 | 36.6 | 35.7 |
| decode, prose | 25.6 | 24.7 | 29.1 | 28.8 | 28.8 |

The unmodified upstream column separates engine work from ordinary
`llama.cpp` progress: **at the same version, v0.7 reads 57–75% faster and
writes 17–27% faster than upstream.**

Absolute numbers move by ±10–15% between sessions (iGPU clocks and heat), so
version decisions were always taken on **paired** measurements — same session,
alternating runs, with the feature switched off via its environment variable.
Example: in the 15:56 session, with the conversation cache emptied before each
version, v0.7 scores 502/453 and v0.8 524/481: **+4.4% and +6.2% prefill**,
matching the +3.8% seen with `llama-bench`, decode unchanged.

## `llama-bench`, 1,024-token blocks

Alternating turns, medians; the "paired" gain is with and without the new
feature in the same session:

| version | pp1024 tok/s | paired gain |
|---|---|---|
| v0.4 | ~575 | |
| v0.5 | 644 | |
| v0.6 | 722–725 | |
| v0.7 | 748 | +3.6% (15 samples/side) |
| v0.8 | 775.0–778.5 | +3.8% |
| v0.9 | 825.1 vs 787.1 | **+4.8%** |
| v0.10 | 835.3 vs 821.0 | **+1.74%** (`GGML_VK_DISABLE_X5_MOE_TYPES=1`) |
| v0.11 | 860.1 vs 845.7 | **+1.70%** (`GGML_VK_DISABLE_X5_CONV2D_BF16=1`) |
| v0.12 | 871.3 vs 855.9 | **+1.80%** (`GGML_VK_DISABLE_X5_RMS_SCALE=1`) |
| v0.13 | 890.2 vs 873.8 | **+1.88%** (E1+E3) |

## Per-block cost

v0.11 profile of a 1,024-token block: 1,185–1,205 ms. Largest items: dense
matmuls 310.8 ms, hyper-connections 180.4, expert gate/up 172.9, expert down
132.9, `HC_POST_SIGMOID_GATE` 89.8, gated delta net 48.2, state conv 28.2,
PLE conv 0.87.

v0.12 and v0.13 remove another ~14 ms (`RMS_NORM`+`SCALE`) and ~28.7 ms
(`RMS_NORM_GATE` replaces `RMS_NORM_MUL` + `SIGMOID` + `MUL`) per block.

Decode: ~37 ms per token at short context, ~23 ms of it in memory-bound
matrix-vector products. This is why decode gains are modest: at 3B active
parameters the token step is already close to DRAM bandwidth.

## Context and memory

| context | GTT at load | notes |
|---|---|---|
| 458,752 | 31.9 GiB | measured |
| 589,824 | 37.5 GiB | measured |
| **655,360** | **40.0 GiB** | **maximum with MTP** (~43 MiB per 1,000 tokens) |
| 1,048,576 | ~53 GiB | does not fit with MTP; fits without it but decode is ~17% slower, so it was dropped |

The hard limit is `ttm.pages_limit` = 44 GiB (total GTT 50 GiB). 688,128 tokens
(~41.4 GiB) was rejected as too close to the ceiling. Model load takes 5.5–12 s.

At 149,674 tokens actually in context: prefill 197 tok/s, decode 29.1 tok/s
(694/887 draft tokens accepted), GTT 35.6 GiB after filling, no driver errors.
Decode at a short context stays around 33 tok/s regardless of `-c`: the
allocated ceiling is not the cost, the tokens in use are.

## Tuning that did not help

- `--spec-draft-n-max 2`: reasoning −8%, prose −12%, rewriting −21%, code +2%.
  Stays at 1.
- `-ub 2048`: no gain (708–739 vs 748–751 tok/s on 4,096 tokens). Stays 1024.
- Context above 655,360 with MTP: does not fit; without MTP it costs 17% decode.

## Another model, speed only: Gemma 4 26B-A4B

The binary also serves other architectures — the X5 kernels simply do not
engage for them. Measured 2026-12-13 against the `llama.cpp` build normally
used for Gemma, same arguments (`-c 262144 -ub 1024`, separate MTP file,
`--spec-draft-n-max 4 --spec-draft-p-min 0.85`), alternating runs:

| test | X5 engine | upstream build | delta |
|---|---|---|---|
| `llama-bench` pp1024 | 673.0 tok/s | 626.1 | **+7.5%** |
| `llama-bench` tg128 (no speculation) | 18.01 | 18.21 | −1.1% |
| server prefill, 10,734-token prompt | 553.4 tok/s | 509.1 | **+8.7%** |
| server decode with MTP | 20.04 tok/s | 18.92 | **+5.9%** |
| draft acceptance | 68.0% | 70.0% | — |

Only the generic parts apply (the dense `x5_mm` tile covers `Q6_K`, the 72-byte
shared-memory stride, the private Mesa): the Q6_K expert matmuls, the two-pass
head and the router changes are gated to Qwen4. **Quality on Gemma was not
validated** — this is a speed comparison, not an endorsement.

## How to reproduce

`tools/turns.py` runs `llama-bench` with alternating on/off turns and prints
the median and max per series; `tools/guard.sh` refuses to start when the GPU
is already busy; `tools/bench.sh` sets the model, the private Mesa driver and
the server-style arguments. Never benchmark while compiling, and treat a
difference under 1% as noise: that threshold was the acceptance bar for every
change in this repository.
