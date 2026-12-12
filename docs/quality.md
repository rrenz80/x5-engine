# Quality assurance

The rule of this project: **an optimization is accepted only if the whole model
still computes what it computed before.** Unit kernel tests are necessary but
not sufficient — several kernels passed `test-backend-ops` and still broke the
model (missing barrier, a workgroup writing past its data, a fusion that never
engaged).

## Whole-model numeric check

`tools/verify.sh` evaluates three long texts (Italian, C++, English, 12,000
tokens each, 35,997 positions) and records, for every position, the true
token's log-probability and the 256 most probable tokens. `tools/compare.py`
then compares two such files and reports:

- mean NLL and perplexity of each run,
- per-position NLL deltas and their standard error,
- top-1 agreement and KL divergence between the distributions,
- counts of positions worse/better by more than 0.1, 0.5, 1.0.

The reference run uses the **exact output head** (`LLAMA_X5_HEAD_EXACT=1`) so
that head approximations do not mask engine errors.

Two regimes are used: `b512` (512 tokens per step, the prompt-processing shape)
and `b1`/speculative. Where a change only reorders arithmetic, the output files
must be **byte-for-byte identical** (`cmp`); where associativity genuinely
changes, the acceptance bar is |ΔNLL| ≈ 0 within its standard error
(~0.0009) and symmetric per-position differences.

## Results

| comparison | mean NLL Δ | top-1 same | verdict |
|---|---|---|---|
| v0.5 vs upstream `7de1119` | −0.0005 ± 0.0013 (PPL 2.6375 vs 2.6387) | — | indistinguishable |
| v0.9 vs v0.8 (GDN scan reassociation) | +0.00051 ± 0.00090 | 97.62% | noise; differences smaller than reference-to-reference |
| v0.10 vs v0.9 (`iq2_*`/`iq1_m` f16 decode) | +0.00080 ± 0.00089 | 97.69% | noise; switching it off is byte-identical |
| v0.11 vs v0.10 (fused PLE conv, different tap order) | −0.00083 ± 0.00093 | 97.61% | noise; switching it off is byte-identical |
| v0.12 vs v0.11 (`RMS_NORM`+`SCALE`) | 0 | 100% | **byte-identical** |
| v0.13 vs v0.12 (gate fusion) | 0 | 100% | **byte-identical** |

For v0.9, the per-position picture is symmetric: 2,763 positions worse by >0.1
vs 2,687 better, 408 vs 427 by >0.5 — and **smaller than the differences between
two reference runs of the same version** (3,623 vs 3,592, KL 1.70e-2 vs 7.96e-3).
In a recurrent scan the metric must be NLL, not argmax.

## Output head

Measured on 4,500 positions against the exact computation: same top-1 in
**100%** of cases, identical top-20/top-p 0.95 candidate sets in **100%**, maximum
distance between the two distributions **1.3e-6**. In 7 positions one tail token
(with up to 1.6% probability) is under-scored. Clients that disable top-k and
top-p would notice a small difference; `LLAMA_X5_HEAD_EXACT=1` removes the
approximation at ~8% decode cost.

## Server smoke test

Each release runs a full `llama-server` smoke test on a dedicated port: tool
calls, JSON output, streaming, a long prompt, 12 parallel requests, long
requests issued together, cancellation, conversation save/resume, and a
byte-identical file copy. All releases from v0.8 to v0.13 passed with "no
failed tests"; load times 6.5–11.8 s.

One v0.13 run was interrupted by a transient `amdgpu_vm_validate()` error
("Not enough memory for command submission") that did not reproduce: the
complete run passed with GTT constant at 25.9 GiB, no growth, no journal
errors. This is the known driver instability of this APU, not a leak in the
engine.

## Behavioral battery

An 8+8 suite (8 reasoning + 8 coding tasks, hidden checks, temperature 1.0):

- v0.2: 15/16 (c4: local variable not assigned), upstream b12977: 16/16
- **v0.13 in production: 15/16** — 8/8 reasoning, 7/8 coding (c4 again: `pos`
  not assigned)
- c4 repeated 8 times single-shot: 6 OK / 2 KO, always the same mistake
- in a coding harness, c4 passes 11/11 and r3 3/3

So the single failures are sampling noise at temperature 1.0, and c4's mistake
is a first-draft slip the harness recovers. This is not a leaderboard: it is
the check that the engine did not damage the model's behavior.

## Reproducing

`tools/verify.sh` needs a stored reference and three ~12,000-token texts; see
[docs/build.md](build.md#quality-reference) for how to generate both.
