# X5 Engine

A `llama.cpp` fork tuned for one specific machine: an **AMD Radeon 890M (gfx1150) iGPU running Vulkan/RADV** running **Qwen4-35B-A3B** at `IQ3_S` quantization.

On that hardware it reads prompts **up to ~90% faster** and generates **~20% faster** than the upstream Vulkan backend, with the same model quality.

```
                 prefill (tok/s)            decode (tok/s)
prompt          26,520 tok   2,206 tok     reasoning  code   prose
stock b12977        306         323           27.6     29.9   25.6
upstream 7de1119    334         364           26.5     28.9   24.7
X5 engine v0.7      586         571           33.0     36.6   28.8
```

*(same server flags, same prompts, one run per value; later versions add another +19% prefill on `llama-bench` — see [docs/benchmarks.md](docs/benchmarks.md))*

## What it is

A patch series (21 commits) on top of `llama.cpp` at `7de1119` (2026-12-10). It adds hand-written Vulkan compute kernels and graph fusions for the operations that dominate this model on this GPU: MoE expert tiles, hyper-connections, gated delta net, the two-pass output head, dense matmuls. Nothing outside `ggml-vulkan` changes, so the server binary keeps the standard `llama-server` OpenAI-compatible API and drops into `llama-swap` like any other build.

What the model is, which kernel serves which part of it, and what was not verified: [docs/model.md](docs/model.md).

It is **not** a general-purpose speedup: it is compiled and measured for `gfx1150` with `subgroup_size = 64`, 16 CUs, and Qwen4's expert/tensor shapes (`IQ3_S`, 3B active parameters). Other GPUs are untested.

## Results in detail

On a 1,024-token block (`llama-bench`, alternating runs, median):

| version | pp1024 tok/s | gain (paired) |
|---|---|---|
| v0.6 | 722–725 | |
| v0.7 | 748 | +3.6% |
| v0.8 | 775–778 | +3.8% |
| v0.9 | 825.1 | +4.8% vs 787.1 |
| v0.10 | 835.3 | +1.74% vs 821.0 |
| v0.11 | 860.1 | +1.70% vs 845.7 |
| v0.12 | 871.3 | +1.80% vs 855.9 |
| **v0.13** | **890.2** | **+1.88% vs 873.8** |

Generation speed is memory-bandwidth-bound on this APU and gains less: about +12–22% against the `llama-server` previously in service, more on long-context prefill where the fused kernels matter most.

## How it works

| Area | Change |
|---|---|
| Output head | Two passes: a 2-bit copy orders the vocabulary, the real matrix recomputes the top 256 tokens plus 768 always-exact ones |
| Expert routers | BF16 when the F32 weight fits without loss |
| Gated delta net state | Updated in place; then 4 lanes per column with packed rows and `vec4` loads (111 → 49 ms/block); then the whole convolution chain in one dispatch |
| MoE experts | Dedicated write and read tiles; gate and up fused with swiglu in one pass; router weight folded into the last multiply; the fast tile also serves `iq2_s`/`iq2_xs`/`iq2_xxs`/`iq1_m` |
| PLE convolution | BF16 depthwise-conv kernel that enables `fused_conv_2d_dw`: `im2col` (134 MB), k=4 `mul_mat` and the concatenation disappear; 0.87 ms instead of 28.96 |
| QSA attention | Computed only over selected cells (cell lists) instead of the whole cache |
| Hyper-connections | Three large passes instead of many small ones; one subgroup per workgroup; `silu` hoisted |
| Dense matmuls | Own tile with activations converted to F16 once |
| Element-wise fusions | `RMS_NORM`+`SCALE` and norm+gate+sigmoid+mul of the gated delta net, each fused into one kernel, byte-identical output |
| MTP speculation | One decode per round |
| Shared-memory layout | 72-byte stride to avoid LDS bank conflicts |

Per-version detail and the patch-to-feature map: [docs/engine.md](docs/engine.md).

## Build

Requirements: Linux, a Vulkan ICD for the target GPU, `cmake`, a C++17 compiler.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout -b x5-engine 7de1119
git am /path/to/x5-engine/patches/*.patch
cmake -S . -B build2 -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
      -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build2 -j8 --target llama-server llama-bench llama-perplexity \
      llama-batched-bench test-backend-ops
```

The reference setup also runs a **private Mesa 26.2.4** Vulkan driver next to the system one (the system driver was Mesa 26.0.8): see [docs/build.md](docs/build.md) for the exact packages, the ICD JSON, and the release layout.

Typical server arguments used in production (behind `llama-swap`):

```
-np 4 -kvu -c 655360 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
--spec-type draft-mtp,ngram-mod --spec-draft-n-max 1
--jinja --temp 1.0 --top-p 0.95 --top-k 20
```

## Quality

Every version is validated on the whole model, not just on unit kernels: 35,997 positions over Italian, C++ and English text, comparing per-position log-probabilities against a stored reference, plus a full server smoke test (tools, JSON, long prompt, parallel requests, conversation save/resume).

- Where the arithmetic does not change, output is **byte-for-byte identical** to the previous release (`v0.12`, `v0.13`).
- Where associativity changes (gated delta net scan, `f16` decode of `iq2_*`/`iq1_m`, fused PLE conv), the measured NLL difference is **±0.0005–0.0008 with standard error ~0.0009**, i.e. indistinguishable from noise, with symmetric per-position differences.
- Perplexity against unmodified upstream: **2.6375 vs 2.6387** (ΔNLL −0.0005 ± 0.0013).

Details and per-version numbers: [docs/quality.md](docs/quality.md).

## Repository layout

```
patches/      21 commits, in order, on top of llama.cpp 7de1119
docs/         engine, model, benchmarks, quality, build, history, lessons, environment
tools/        guard, bench, turns, verify, compare, profile helpers
```

## Status

Version **v0.13** is in production on the machine this was built for. The optimization program is closed: further candidates (expert-sum fusion, `BN=64`, GLU→down fusion, block form of the gated delta net, denser matmul tiles) were **measured or prototyped and rejected** — the numbers are in [docs/history.md](docs/history.md), because the negative results are as useful as the positive ones.

Scope limits up front: one GPU model, one model family, one quantization tested; no effort made to keep other backends or other GPUs fast or correct. Treat it as a case study in squeezing a Vulkan backend for an APU, not as a drop-in upstream replacement.

## License

MIT — the same license as `llama.cpp`. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The model weights are not distributed here; Qwen4-35B-A3B is licensed by its publisher.
