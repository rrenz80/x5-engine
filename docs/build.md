# Building

## Prerequisites

- Linux (developed on Ubuntu 26.04, kernel 7.0.0), CMake, a C++17 compiler.
- A Vulkan loader and an ICD for the target GPU. Developed against a private
  Mesa 26.2.4 RADV driver; the distribution driver may work but was not
  validated.
- The model files (GGUF + vision projector) are not included.

## 1. Get the sources and apply the patches

```bash
mkdir -p ~/opt/x5-engine && cd ~/opt/x5-engine
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout -b x5-engine 7de1119
git -c user.name="x5-engine" -c user.email="x5@localhost" am /path/to/patches/*.patch
```

Alternatively `tools/apply-patches.sh /path/to/patches` from inside the
`llama.cpp` directory does the same.

## 2. Build

```bash
cmake -S . -B build2 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build2 -j8 --target llama-server llama-bench llama-perplexity \
  llama-batched-bench test-backend-ops llama-quantize
```

`tools/build.sh [build-dir]` wraps this with logging.

## 3. Private Mesa (optional but used for all measurements)

The system driver was Mesa 26.0.8; the engine was tuned with Mesa 26.2.4
unpacked next to it, so the system installation is untouched.

```bash
mkdir -p mesa/deb mesa/root mesa/lib && cd mesa/deb
apt-get download mesa-vulkan-drivers=26.2.4-1ubuntu1~26.04.1 \
  libllvm22=1:22.1.2-1ubuntu1 \
  libdrm2=2.4.134-3~ubuntu0.26.04.1 \
  libdrm-amdgpu1=2.4.134-3~ubuntu0.26.04.1 \
  libz3-4=4.13.3-1build1
for f in *.deb; do dpkg-deb -x "$f" ../root; done
cd ../root/usr/lib/x86_64-linux-gnu
cp -P libvulkan_radeon.so libLLVM*.so* libdrm.so.2* libdrm_amdgpu.so.1* libz3.so.4 ../../../../lib/
cd ../../../..   # back to mesa/
cat > radeon_x5.json <<JSON
{"ICD": {"api_version": "1.4.354",
         "library_path": "$PWD/lib/libvulkan_radeon.so"},
 "file_format_version": "1.0.1"}
JSON
```

Then run anything with:

```bash
VK_DRIVER_FILES=$PWD/mesa/radeon_x5.json \
LD_LIBRARY_PATH=$PWD/llama.cpp/build2/bin:$PWD/mesa/lib \
  ./llama.cpp/build2/bin/llama-server ...
```

`tools/run-with-mesa.sh` sets both variables for an arbitrary command.

## 4. Release layout

The original setup keeps builds as immutable releases addressed by a symlink:

```
~/opt/x5-engine/
  llama.cpp/     source, branch x5-engine; build2/ = binaries
  mesa/          private driver
  releases/v0.13/  llama-server, llama-bench, llama-perplexity,
                   llama-batched-bench and the ggml shared libraries
  current -> releases/v0.13
```

Copy release files **without `cp -a`**: `llama-server`'s modification time is
part of the saved-conversation signature, so preserving it changes cache
invalidation. Switching versions is `ln -sfn releases/v0.12 current` and takes
effect at the next model load, no restart.

## 5. Serve

```bash
current/llama-server --port 8300 --host 127.0.0.1 \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  -np 4 -kvu -c 655360 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 1 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 20
```

`-c 655360` is the maximum context that fits with MTP on this APU (40 GiB GTT);
use 458,752 or 262,144 to leave memory for other services.

## Quality reference

`tools/verify.sh` compares a run against a stored reference. To create one:

1. Put three long texts (≥12,000 tokens each) in `texts/` — the reference used
   Italian, C++ and English.
2. Build `tools/engine_eval.cpp` against the build tree:

   ```bash
   g++ -O2 -std=c++17 tools/engine_eval.cpp \
     -I llama.cpp/include -I llama.cpp/ggml/include \
     -L llama.cpp/build2/bin -lllama -lggml -lggml-base -lggml-cpu -o engine_eval
   ```

3. Run it in the 512-token regime with the exact head:

   ```bash
   LLAMA_X5_HEAD_EXACT=1 X5_CTX=12288 \
     VK_DRIVER_FILES=$PWD/mesa/radeon_x5.json \
     LD_LIBRARY_PATH=llama.cpp/build2/bin:$PWD/mesa/lib \
     ./engine_eval MODEL ref.bin b512 12000 texts/it.txt texts/cpp.txt texts/en.txt
   ```

4. Compare two runs with `tools/compare.py ref.bin new.bin`.

The file layout is a struct of 8 + 8×256 bytes per position: token id and NLL,
then 256 (id, log-probability) pairs — see `tools/engine_eval.cpp`.

## Benchmark

`tools/bench.sh <release-dir> [llama-bench args]` runs `llama-bench` with the
production flags; `X5_MESA=1` selects the private driver.
`tools/turns.py <dir> <turns> <reps> "<bench args>" "on:VAR=1" "off:"` runs
alternating turns and prints medians — the only reliable way to compare on this
GPU.
