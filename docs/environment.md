# Environment

The engine was developed for one machine, and several of its choices only make
sense there.

## Hardware

| | |
|---|---|
| CPU/APU | AMD Ryzen AI 9 HX 370 |
| GPU | Radeon 890M (`gfx1150`), 16 CUs, subgroup size 64 |
| Memory | 64 GB DDR5-5600, dual channel; ~89.6 GB/s theoretical shared between CPU and GPU; GPU reads measured up to 83.5 GB/s |
| NPU | XDNA 2 — present, not used |
| OS | Ubuntu Server 26.04, kernel 7.0.0 |
| Driver | Vulkan 1.4 via RADV; Mesa 26.2.4 unpacked next to the system Mesa 26.0.8 |

Because the GPU has no dedicated VRAM, everything is GTT (system RAM exposed to
the GPU). The practical ceilings:

- `amdgpu.gttsize=51200` → 50 GiB of GTT.
- `ttm.pages_limit=11534336` → **44 GiB per single buffer**, the real constraint
  for KV cache plus weights.
- 60 GB of RAM visible to the OS; the rest is reserved by firmware and the iGPU.

A buffer larger than the `ttm` limit puts the driver into a swap loop
(100% CPU, minutes to load) instead of failing cleanly, which is why the context
presets stop at 655,360 tokens.

## Driver packaging

The measurements use Mesa 26.2.4 from the distribution's `resolute-updates`
pocket, unpacked into a private directory and selected with an ICD JSON file
`VK_DRIVER_FILES=...` plus `LD_LIBRARY_PATH`. The system driver is untouched.
[docs/build.md](build.md) has the commands. This matters because the engine was
tuned against 26.2.4's RADV; behaviour on other Mesa versions was not validated.

## Model

`Qwen4-35B-A3B GSQ-RCO IQ3_S`, split in two GGUF shards, plus
`mmproj-Qwen4-35B-A3B-BF16.gguf` for vision. ~3B active parameters per token,
engram embeddings, gated delta net and QSA attention layers, `IQ3_S` expert
weights — a shape the upstream Vulkan backend handles correctly but not fast:
its generic expert kernels decode 3-bit weights one block at a time.

The model in detail, with the kernel-to-component map and the list of things
that were not verified: [model.md](model.md).

## Serving integration

The engine is just a `llama-server` build, so it plugs into `llama-swap` as a
preset with an OpenAI-compatible endpoint:

```yaml
qwen4-35b-a3b-iq3s-640k:
  cmd: >
    ${conv} avvia
    /path/to/current/llama-server
    --port ${PORT} --host 127.0.0.1
    -m .../Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
    --mmproj .../mmproj-Qwen4-35B-A3B-BF16.gguf
    -np 4 -kvu -c 655360 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
    --spec-type draft-mtp,ngram-mod --spec-draft-n-max 1
    --jinja --temp 1.0 --top-p 0.95 --top-k 20
  env:
    - LD_LIBRARY_PATH=/path/to/current
    - VK_DRIVER_FILES=/path/to/mesa/radeon_x5.json
  checkEndpoint: /pronto
  ttl: 300
```

Two constraints found in production:

- **One resident model.** At 31.9–40 GiB of GTT a Qwen4 preset cannot coexist
  with a large Ollama model or a second `llama-server`; the GPU memory
  allocator fails with `BO_VA (-12)` and, in the worst case, leaves a server
  stuck in uninterruptible sleep until reboot. `llama-swap` alternates presets,
  so give it exclusive use.
- **Saved conversations.** The preset wraps the server with a small script
  (`${conv} avvia`) that persists conversation state to disk and restores it on
  the next load, so switching models does not lose the chat. It is not part of
  this engine; it only cares about `llama-server`'s modification time, which is
  why release files are copied without preserving timestamps.

## What was *not* tested

- GPUs other than `gfx1150`, and Mesa versions other than 26.2.4.
- Quantizations other than `IQ3_S` for this model family; other models
  entirely.
- ROCm/HIP backends. The NPU.
- Training, LoRA, quantize flows (the build targets `llama-quantize` but the
  engine kernels are inference-only).
