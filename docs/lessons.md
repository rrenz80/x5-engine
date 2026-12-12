# Lessons

Everything here cost a failed run, a wrong number or a wedged driver.

## Correctness

1. **Kernel tests can pass while the model is wrong.** `test-backend-ops` covers
   shapes and dtypes, not graph placement or workgroup bounds. Always run the
   whole model (`verify.sh`) before believing a kernel.
2. **Workgroup counts round up.** Every invocation past the end of the data must
   return without writing. A single stray write showed up as perplexity 7.18.
3. **A barrier is required before reading from shared memory what other lanes
   wrote.** Without it the kernel was fine in isolation and produced NaN only
   on the model.
4. **A fusion can be approved and then cancelled by a generic guard.** A `CPY`
   node is a view of its own destination (`src[1]`); without
   `op_srcs_fused_elementwise` the identical source/destination pair disables
   the fusion. The `[overlap]` trace named the pair; it was not the history
   compared against itself.
5. **Two operations can be adjacent in the model graph and still be split by
   the backend reorder.** The 60 `RMS_NORM`/`SCALE` pairs are #53→#54 and
   #56→#57 in the graph, but `used` is only marked when the set is closed and
   the reorder separated them by 7–8 nodes. The fusion needed an explicit pull
   (`pull_rms_norm_scale`) to ever engage.
6. **A fusion that never lights up is worse than no fusion**: it is dead code
   that looks like a gain. After every change, confirm the new row in the
   profile and that the whole block dropped — the graph the model really uses
   is the one after reordering, not the one printed by `GGML_SCHED_DEBUG=2`.

## Performance modelling

7. **A new tile can slow an operation it does not touch.** The state-conv tile
   cost 1,350 → 1,409 ms per block, with 169 → 200 ms on an unrelated
   hyper-connection kernel. Compare the whole block, never a single row.
8. **Do not confuse L2 with DRAM.** A "1.45 passes over the weights" model was
   actually describing L2 traffic (0.43 MiB matrix vs ~2 MB L2); measured, the
   down projection already runs near one DRAM pass, at 74.5% of its floor.
   That killed `BN=64` for free.
9. **A saving can be real and still lose.** Dropping 69.2 MB/layer of f16
   staging was real, but reading f32 weights doubled inner-loop loads:
   −3.35% instead of +3%.
10. **A pinned tile can be optimal while the model says otherwise.** The dense
    matmul volume model predicted `128,64`; measured it is 10.3% worse.
    Measurement wins, then fix the model.

## Measurement

11. **Paired turns or nothing.** iGPU clocks and heat move absolute numbers by
    10–15% between sessions; only alternating on/off runs in the same session
    decide whether a change is real. Below 1% is noise.
12. **Never benchmark while anything compiles.** `nice` is not enough: the
    memory bandwidth is shared.
13. **Check the bench command, not just the result.** `bench.sh` already passes
    `-ub 1024`; `llama-bench` concatenates repeated arguments, so an extra
    `-ub` produces two result rows and the median script mixes them.
14. **A GPU guard only protects the start.** The guard refuses to start when a
    model is already loaded, but cannot stop someone loading one mid-run; a
    long test needs a watcher that stops the process if the machine becomes
    busy.

## This GPU specifically

15. **One workgroup = one subgroup (64).** It is the fastest arrangement on 16
    CUs and avoids cross-subgroup barriers.
16. **72-byte shared-memory stride** removes LDS bank conflicts for these row
    lengths; F16 column staging padded by 64 values has the same effect on the
    dense tile.
17. **No 8- or 16-bit loads in inner loops**, prefetch reads, and treat
    subgroup shuffle as cheaper than LDS round-trips.
18. **Decode is bandwidth-bound, prefill is not.** At 3B active parameters a
    token step is ~37 ms, ~23 of them matrix-vector products close to the DRAM
    ceiling: optimization effort belongs in prompt processing.
19. **A wrong shader can wedge the amdgpu driver.** Bound every loop, put a
    `timeout` around every test, never `kill -9` a `llama-server`, and expect
    occasional transient `amdgpu_vm_validate` / `BO_VA` errors that are driver
    bugs, not your kernel (confirm with a clean rerun and constant GTT).

## Process

20. **Write the cost model first and try to falsify it on CPU.** Half the
    candidates in [history.md](history.md) died there without touching the GPU.
21. **Report the numbers even when the answer is no.** The rejections are why
    the next person does not repeat them.
