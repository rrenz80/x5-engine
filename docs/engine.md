# Engine

## Target

| | |
|---|---|
| GPU | AMD Radeon 890M (`gfx1150`), 16 CUs, subgroup size 64, KHR cooperative matrix 16×16×16 F16→F32 |
| API | Vulkan 1.4 via RADV |
| Model | Qwen4-35B-A3B, MoE 35B total / ~3B active, `IQ3_S`, BF16 vision projector ([details](model.md)) |
| Backend base | `llama.cpp` `7de1119` (2026-12-10), branch `x5-engine` |

All changes live in `ggml/src/ggml-vulkan`: kernels in `vulkan-shaders/`, graph
building, dispatch and fusions in `ggml-vulkan.cpp`. The CPU backend, CUDA,
and the public `llama-server` API are untouched.

## What dominates a 1,024-token block (v0.11 profile)

One block costs roughly 1,185–1,205 ms:

| operation | ms |
|---|---|
| dense `MUL_MAT` (attention projections etc.) | 310.8 |
| hyper-connection mixing (`X5_HC_MIX`) | 180.4 |
| MoE expert gate/up (`X5_MOE_GLU`) | 172.9 |
| MoE expert down (`MUL_MAT_ID_MUL`) | 132.9 |
| `HC_POST_SIGMOID_GATE` | 89.8 |
| `GATED_DELTA_NET` | 48.2 |
| state convolution (`X5_CONV`) | 28.2 |
| PLE depthwise conv (`CONV_2D_DW`) | 0.87 |

Per generated token, about 37 ms, 23 of which in memory-bound matrix-vector
products: decode on this APU is close to the DRAM bandwidth ceiling, which is
why engine work buys more prefill than generation.

## Internals worth knowing

- **One workgroup = one subgroup (64 lanes).** Larger workgroups add barriers
  without buying occupancy on 16 CUs; the kernels are built around 64-lane
  groups and `subgroupAdd`/`subgroupShuffle` instead of LDS reductions.
- **72-byte shared-memory stride** for row staging: 8-byte padding removes LDS
  bank conflicts for the row lengths this model uses.
- **F16 staging**: activations are converted to F16 once and reused by the
  dense and expert tiles rather than converted per multiply.
- **Exact output head is not the default**: the 2-bit vocabulary copy only
  orders candidates; the top 256 are recomputed exactly, plus 768 tokens that
  are always exact (special tokens and rows the copy approximates worst). Top-1
  agreement with the exact head is 100% in 4,500 positions; the maximum
  distribution distance is 1.3e-6. `LLAMA_X5_HEAD_EXACT=1` restores the fully
  exact head at ~8% decode cost.
- **Graph fusions need scheduler help.** Two operations can be adjacent in the
  model graph and still be separated by the backend's reordering; the
  `RMS_NORM`/`SCALE` fusion needed an explicit pull in the reorder pass
  (`pull_rms_norm_scale`) to ever light up. Similarly, a fused pair can be
  undone by the generic `need_disable` check when the source is a view of its
  own destination (the `CPY` case).

## Versions

| version | commit | adds |
|---|---|---|
| v0.1 | `c75c9f4` | GDN state in place, `IQ3_S` expert kernel, two-pass output head, BF16 routers, one MTP decode per round, per-tensor precision choice |
| v0.2 | `8baf990` | QSA attention over cell lists, private Mesa |
| v0.3 | `81664ef` | expert read tile, router weight folded into the last multiply (first production version) |
| v0.4 | `12f7f7f` | hyper-connections in three passes |
| v0.5 | `9228d21` | expert gate/up in one pass, 72-byte shared-memory stride, own dense matmul |
| v0.6 | `0f272e0` | expert read tile rewritten (`x5_moe`), same arithmetic |
| v0.7 | `757c407` | hyper-connections v2, same arithmetic |
| v0.8 | `4919efc` | whole gated delta net convolution chain in one dispatch, same arithmetic |
| v0.9 | `5d0b61d` | gated delta net scan: 4 lanes per column, packed rows, `vec4` loads (111 → 49 ms/block) |
| v0.10 | `4787cfb` | fast expert tile also for `iq2_s`/`iq2_xs`/`iq2_xxs`/`iq1_m` (f16 decode, not byte-identical) |
| v0.11 | `f7dd88c` | BF16 depthwise conv kernel for the PLE conv; enables `fused_conv_2d_dw` |
| v0.12 | `7e75f67` | fuse `RMS_NORM` with the scalar `SCALE` of the GDN l2 norm (`RMS_NORM_SCALE`) |
| v0.13 | `0d91ba8` | gate fusion: `SIGMOID`+`MUL` (fallback) and norm+gate+sigmoid+mul in one pass (`RMS_NORM_GATE`), which absorbs the fallback |

## Patch map

| patch | feature |
|---|---|
| 0001 | GDN state in place; `IQ3_S` expert kernel |
| 0002 | two-pass output head; BF16 routers |
| 0003 | one MTP decode per round; no 8-bit input for spec decode |
| 0004 | QSA attention over cell lists |
| 0005–0006 | `x5_mm_id` tile for `MUL_MAT_ID` with many tokens; expert weights of a fake expert |
| 0007–0008 | hyper-connection mix (v1) and the missing barrier in `x5_hc_down` |
| 0009–0011 | MoE gate/up in one pass; 72-byte shared-memory stride; dense `MUL_MAT` tile |
| 0012 | `x5_moe` expert tile for prompt processing |
| 0013 | hyper-connection mix v2 (one subgroup per workgroup) |
| 0014 | gated delta net convolution chain in one dispatch |
| 0015 | gated delta net scan, 4 lanes per column with packed rows |
| 0016 | fast expert tile for `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_m` |
| 0017 | BF16 depthwise convolution (PLE) |
| 0018 | perf logger prints shapes for `UNARY` and `GLU` dispatches (tooling) |
| 0019 | fuse `RMS_NORM` + `SCALE` |
| 0020 | fuse gate `SIGMOID` + `MUL` (E1) |
| 0021 | fuse norm + gate + sigmoid + mul (`RMS_NORM_GATE`, E3) |

## Runtime switches

Every feature can be turned off to bisect a problem; all are read at graph
build time and can be set in the environment of the server process.

| variable | disables |
|---|---|
| `LLAMA_X5_DISABLE=1` | output head and router changes |
| `LLAMA_X5_SPEC_DISABLE=1` | speculative changes |
| `LLAMA_X5_HEAD_EXACT=1` | (enables) exact output head |
| `LLAMA_X5_DISABLE_X5_MOE`, `..._MOE_PP`, `..._MM`, `..._MM_ID`, `..._HC`, `..._HC2`, `..._FA` | the corresponding kernels |
| `GGML_VK_DISABLE_GDN_INPLACE` | in-place GDN state |
| `GGML_VK_DISABLE_X5_MOE_TYPES` | fast tile for the extra `iq*` types |
| `GGML_VK_DISABLE_X5_CONV2D_BF16` | BF16 depthwise convolution |
| `GGML_VK_DISABLE_X5_RMS_SCALE` | `RMS_NORM`+`SCALE` fusion |
| `GGML_VK_DISABLE_X5_GATE_FUSE` | gate `SIGMOID`+`MUL` (E1) |
| `GGML_VK_DISABLE_X5_RMS_GATE` | `RMS_NORM_GATE` (E3) |
| `GGML_VK_PERF_LOGGER=1` | (enables) the per-dispatch timing log |

The performance logger is the workhorse: it prints one line per dispatch with
shape, call count and total microseconds, which is how every optimization in
this repository was decided.
