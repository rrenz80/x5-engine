# The model

The engine was written for one model; its kernels exist because of this model's
shapes. This page collects what is actually documented about it in this
project, and marks what was **not** verified.

## What it is

| | |
|---|---|
| Model | **Qwen4-35B-A3B**, MoE with ~35B total parameters and ~3B active per token |
| Build tested | `Qwen4-35B-A3B GSQ-RCO IQ3_S`, two GGUF shards |
| Vision | separate `mmproj-Qwen4-35B-A3B-BF16.gguf` projector |
| Weights | **not distributed here**; obtained from the publisher, under the publisher's license |
| Tested scope | this model only, this quantization only |

The `GSQ-RCO` build is the `IQ3_S` quantization used for every measurement in
this repository. Nothing here was validated on another model, another
quantization of this family, or on the same model with a different vision
projector.

## Architecture pieces the engine targets

The engine does not know the model by name: it reacts to the operations the
model produces. The mapping below is the one that appears in the profile and in
the patch series. Descriptions are limited to what the project documents; the
exact layer counts, expert count per layer and attention layout are **not**
documented here (see [What was not verified](#what-was-not-verified)).

| Component | What it is (as documented here) | Engine work |
|---|---|---|
| **MoE experts** | 3-bit (`IQ3_S`) expert matrices; gate/up and down projections with a router | `x5_moe` write and read tiles, gate/up fused with swiglu, router weight folded into the last multiply, fast tile for `iq2_*`/`iq1_m` |
| **Hyper-connections** | mixing of layer streams; profile shows `X5_HC_MIX` and `HC_POST_SIGMOID_GATE` at 180.4 and 89.8 ms per 1,024-token block | three large passes instead of many small ones, one subgroup per workgroup, `silu` hoisted |
| **Gated delta net** | recurrent layer with a convolution over the state and a scan; 111 → 49 ms/block after the scan rewrite, 48.2 ms afterwards | state updated in place, convolution chain in one dispatch, 4 lanes per column with packed rows and `vec4` loads |
| **QSA attention** | attention computed over selected cells, not the whole cache | cell-list attention kernel (`top_k` rows) |
| **PLE (per-layer embeddings)** | per-layer token embeddings; the GGUF has a `per_layer_token_embd` tensor, offloaded to CPU in every preset. The acronym expansion is inferred from that tensor name and is not otherwise documented | BF16 depthwise convolution kernel; with `fused_conv_2d_dw` the `im2col`, k=4 `mul_mat` and concatenation disappear (0.87 ms instead of 28.96) |
| **Output head** | large vocabulary with a low-bit copy used only to order candidates | two-pass head: top 256 recomputed exactly plus 768 always-exact tokens; top-1 agreement 100% in 4,500 positions, max distribution distance 1.3e-6 |
| **MTP** | multi-token-prediction draft used for speculative decoding | one decode per round; `draft-mtp,ngram-mod` with `--spec-draft-n-max 1` |
| **Engram embeddings** | named as part of the architecture in [environment.md](environment.md); no dedicated kernel | — |

## Why prefill gains and decode does not

With ~3B active parameters per token, decoding is one pass of mostly
matrix-vector products over the active experts: on this APU it costs ~37 ms per
token, ~23 ms of which are memory-bound. It sits against the DRAM bandwidth
ceiling (~83.5 GB/s GPU reads measured), so a better kernel buys little.

Prompt processing, by contrast, is full matrix-matrix work over the same
weights, where tile shape, staging and fusion matter. That is where the engine
work pays off, and the profile shows it: a 1,024-token block is 1,185–1,205 ms
(v0.11), dominated by dense matmuls (310.8 ms), hyper-connections (180.4),
expert gate/up (172.9) and expert down (132.9).

## Measured gains on this model

Tokens per second, same server flags, same prompts, one run per value:

| | previous `llama-server` | upstream `llama.cpp` `7de1119` | X5 engine v0.7 |
|---|---|---|---|
| prefill, 26,520-token prompt | 306 | 334 | **586** (+91% vs previous, +75% vs upstream) |
| prefill, 2,206-token prompt | 323 | 364 | **571** (+77% / +57%) |
| decode, reasoning | 27.6 | 26.5 | **33.0** (+20% / +24%) |
| decode, code | 29.9 | 28.9 | **36.6** (+22% / +27%) |
| decode, prose | 25.6 | 24.7 | **28.8** (+12% / +17%) |

Later releases add more prefill on top: `llama-bench` 1,024-token blocks went
from 722–725 tok/s (v0.6) to **890.2** (v0.13), each step measured in paired
on/off runs ([benchmarks.md](benchmarks.md)).

At 149,674 tokens actually in context: prefill 197 tok/s, decode 29.1 tok/s,
694 of 887 draft tokens accepted, no driver errors.

## Context and memory on this model

The model's native maximum context is 1,048,576 tokens (from its metadata). On
this machine the limit is memory, not the model:

| context | GTT at load | note |
|---|---|---|
| 458,752 | 31.9 GiB | |
| 589,824 | 37.5 GiB | |
| **655,360** | **40.0 GiB** | maximum that fits with MTP (~43 MiB per 1,000 tokens) |
| 1,048,576 | ~53 GiB with MTP | does not fit; without MTP it fits but decode is ~17% slower |

The hard ceiling is `ttm.pages_limit` = 44 GiB. Loading takes 5.5–12 s.

## Behavior and quality on this model

- Whole-model perplexity **2.6375 vs 2.6387** for unmodified upstream on the
  same 35,997 positions: no measurable difference.
- 8+8 battery: **15/16** on v0.13 (8/8 reasoning, 7/8 coding); the single
  coding failure is a first-draft slip that recovers in a harness (11/11).
- Thinking mode: the model accepts `reasoning_effort` values `low`, `high`,
  `xhigh` and `none`; `medium` is rejected by the chat template in this build.
  This was observed while wiring the server, not guaranteed by the model card.
- Speculative decoding: one MTP draft per round; `--spec-draft-n-max 2`
  measured worse (reasoning −8%, prose −12%, rewriting −21%, code +2%).

## What was not verified

These points are **not** documented anywhere in this project; do not read this
page as a model specification:

- layer count, number of experts per layer, router configuration, attention
  head layout, vocabulary size;
- exact meaning and placement of *engram embeddings* beyond the name;
- whether the kernels help other quantizations of this model (only `IQ3_S`
  measured) or other models: a **speed-only** test on Gemma 4 26B-A4B is
  reported in [benchmarks.md](benchmarks.md), with no quality validation;
- vision quality through the engine: the projector is loaded and image inputs
  are accepted, but the server smoke test skipped the image check (a missing
  Python imaging library on the test machine), so no image accuracy was
  measured;
- max-context claims beyond 149,674 tokens actually in context; the 655,360
  preset is sized by memory, not validated by a long needle test;
- the model card's own benchmarks or licence details: obtain them from the
  publisher.

## Getting the weights

The GGUF files are not in this repository and are not covered by its license.
Download them from the publisher's distribution channel (the measured build
is the `GSQ-RCO IQ3_S` GGUF plus the `BF16` vision projector) and check the
model's license before redistributing.
