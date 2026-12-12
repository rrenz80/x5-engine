# History

The engine was built between 2026-12-10 and 2026-12-12 in thirteen releases,
then a further round of studies tested the next candidate optimizations. The
interesting part is not only what shipped: roughly half the candidates were
**measured or prototyped and rejected**, and the rejections are documented here
with their numbers.

## Releases

| version | date | what it added | evidence |
|---|---|---|---|
| v0.1 | 12-10 | GDN state in place, `IQ3_S` expert kernel, two-pass head, BF16 routers, one MTP decode per round, per-tensor precision | first working build |
| v0.2 | 12-10 | QSA attention over cell lists, private Mesa | |
| v0.3 | 12-10 | expert read tile, router weight folded | first production version |
| v0.4 | 12-10 | hyper-connections in three passes | |
| v0.5 | 12-11 | expert gate/up one pass, 72-byte stride, dense matmul tile | PPL 2.6375 vs 2.6387 upstream |
| v0.6 | 12-11 | `x5_moe` read tile rewritten | pp1024 722→725 |
| v0.7 | 12-11 | hyper-connections v2 | +3.6% prefill; 586 tok/s on 26.5k prompt |
| v0.8 | 12-11 | GDN convolution chain in one dispatch | +3.8% prefill, byte-identical |
| v0.9 | 12-11 | GDN scan 4 lanes/column, packed rows | +4.8%, NLL +0.00051 ± 0.00090 |
| v0.10 | 12-11 | fast expert tile for `iq2_s`/`iq2_xs`/`iq2_xxs`/`iq1_m` | +1.74%, NLL +0.00080 ± 0.00089 |
| v0.11 | 12-12 | BF16 depthwise PLE conv | +1.70%, conv 28.96 → 0.87 ms |
| v0.12 | 12-12 | `RMS_NORM`+`SCALE` fusion | +1.80%, byte-identical |
| v0.13 | 12-12 | gate fusion E1+E3 (`RMS_NORM_GATE`) | +1.88%, byte-identical |

`pp1024` went from ~722 tok/s (v0.6) to **890.2** (v0.13); end-to-end prefill on
a 26.5k-token prompt went from 306 tok/s (previous server) to 586 (v0.7), and
later releases added roughly 19% more on `llama-bench`.

## Rejected candidates

### Hyper-connection state convolution on its own tile (task 8)

323/323 kernel tests passed and the output was identical, but the profile was
worse: convolution 48.9 → 75.6 ms, `X5_HC_MIX` (not touched) 169 → 200 ms, the
whole block 1,350 → 1,409 ms. A new tile can slow down an operation it does not
touch; always compare the whole block.

### `moe_b_f16` (task 14)

Broke the model, and broke it even with the switch off. Reverted.

### `lpc` table (task 15)

The predicted scaling of lanes per column did not hold: what matters is the
number of reads, not occupancy.

### Dense `MUL_MAT` tile variants (task 21)

The volume model said the serving tile (64×128) was not optimal. Measured:
`128,64` is **10.3% worse** (`pp1024` 834.8 → 748.8; `MUL_MAT` 323.85 →
474.62 ms), `64,64` is 5.5% worse, `64,256` is 60% worse. The volume model was
falsified; the two-subgroup variant was never written. Closed.

### `X5_HC_MIX` write pattern (task 18)

The write pattern is not the bottleneck; the largest remaining lever was worth
0.96%. Closed.

### `HC_POST_SIGMOID_GATE` fusion (task 22)

Maximum margin 0.65%, below the 1% acceptance bar. Closed.

### `B32` / `BN` on the expert tiles (task 23)

At best −5.6% on gate/up, ~0.5% of the block. Closed.

### Expert-sum fusion into the down projection (task 31)

The sum of the 8 experts costs 37.6 ms/block (75.50 MB at 78.3 GB/s = 93.8% of
the read ceiling) and the 8 outputs of a token live in 8 different tiles (one
expert per tile, 1.45 passes over the weights at `BN=32`). A token-major tile
adds +2.0 GB/layer at 32 tokens; atomics save no bytes and lose ordering;
"last expert" and "sum + residual" variants are worth 8.4 ms. A cost model and
37 CPU checks (0 failures) **falsified** the fusion.

The same analysis suggested `BN=64`; measured the same evening: down 121.5 vs
120.9 ms, block within noise. The 1.45-pass figure was **L2, not DRAM** (the
matrix is 0.43 MiB, below the ~2 MB L2); the down projection already runs at
~1 pass and sits at **74.5% of its floor** (writes at 57 GB/s + compute:
132.2 ms measured vs 98.5 theoretical).

### GLU→down fusion (task 32) and its "E1" variant (task 33)

Gate/up is bandwidth-limited (308.0 MB/layer → 3.93 ms floor vs 4.42 measured)
and reads B from an f16 staging buffer (34.6 MB written + 34.6 read). The down
projection is not bandwidth-limited (197.8 MB → 2.53 vs 3.39 = 75%).

- **Full fusion**: swiglu for 32 tokens is 64 KB (the whole LDS); for 16 tokens
  it is 32 KB but the tiles become **2.4546** per expert and L2 pays
  +424.8 MB/layer (2.18 ms) against 102.8 MB saved (1.31 ms) → net **33.8 ms
  worse per block**. Rejected on paper.
- **E1** (drop the staging, read B as f32 in the GLU tile) promised 69.2
  MB/layer = 34.5 ms/block (2.98%) and byte-identical output. Implemented
  (+33/−7 lines, 4 files, kernel tests 1562/1562, output byte-identical), but
  `X5_MOE_GLU` went **173.32 → 201.75 ms (+16.4%)** and `pp1024`
  **851.0 vs 880.5 = −3.35%**. The f32 B doubles loads in the inner loop; the
  tile is not purely bandwidth-bound. Code reverted, no release. **The expert
  path is closed.**

### Block form of the gated delta net (tasks 34 and 36)

The scan costs 1.602 ms/call (54.79 MB, 34.2 GB/s = 41% of the ceiling;
3.758 GFLOP at 2.35 TFLOP/s = 20%); after the 4-lane/packed rewrite reads are
only ~0.16 ms (10%) — the rest is the serial chain and state. `SPLIT` and
`PREFETCH` variants were worth ≤3.7 ms/block, below threshold. The only
candidate above 1% was the UT block form (2.31–2.79× fewer FLOPs), estimated
20–27 ms (1.7–2.3%), but with a new kernel and changed arithmetic.

The prototype decided it: 74.7 ms with unrolled loops, **13.5 ms** without
(min 12.1), against **1.499 ms** for the scan — **8.8× slower**, failing the
<1.2 ms falsifier by 11×. Cause: one column per thread with 128 serial rows,
versus 4 lanes per column with packed reads. **GDN closed** at 48.05 ms/block.

### Down projection tiles (task 35)

197.84 MB/layer: reads 1.670 ms, writes 1.177 ms at the 57 GB/s ceiling, floor
2.847 ms, measured 3.388 = 84%. The remaining ~0.54 ms/layer (21 ms, 1.8%)
looked like barriers/occupancy. The free test — all 18 legal tiles plus the
one-subgroup `64,64,32` — came out flat: 121.24 / 121.04 / 121.72 / 121.60 ms
(0.56%, the one-subgroup variant 0.17% below = noise). The hypothesis was
falsified; the 25% is the access pattern (writes + compute). **Closed.**

### Speculative and batching knobs

- `--spec-draft-n-max 2`: reasoning −8%, prose −12%, rewriting −21%, code +2%.
- `-ub 2048`: no gain (708–739 vs 748–751 tok/s on 4,096 tokens).

### Rejected to protect quality

More compressed hyper-connection weights, GDN state in F16, 8-bit activations
for the experts, F16 output of the experts' last multiply — all refused even
where they would have been faster.

## What remains open

Nothing in the current program: every area above is closed with measurements.
The runner-up ideas (a lane-parallel UT form of the GDN, a second MTP draft
head for Qwen4, a newer Malleus/DFlash engine) are separate projects with
uncertain payoff, not incremental steps. Further gains would need a different
kind of change: new model-level kernels with changed arithmetic (with an NLL
budget), or a different GPU.

## Working method

1. Profile with the Vulkan perf logger; identify an operation above 1% of the
   block.
2. Write a cost model on CPU (headers under `studies/` in the private tree) and
   falsify it *before* touching GPU code. Several plausible fusions died here
   for free.
3. If the model survives, implement behind an environment switch, then check:
   kernel tests with the switch on and off, whole-model byte identity or NLL,
   the profile (the new row must appear and the block must drop), and paired
   `llama-bench` turns. Below 1% it does not go in.
4. If the prediction and the measurement disagree, the measurement wins and
   the model is corrected in the next report. Two of the models in this history
   (expert-sum `BN`, dense matmul volume) were falsified exactly this way.
