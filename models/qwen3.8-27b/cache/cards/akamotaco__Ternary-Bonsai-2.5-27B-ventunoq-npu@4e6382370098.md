---
license: apache-2.0
language:
- en
- ko
pipeline_tag: text-generation
library_name: llama.cpp
base_model:
- prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- Qwen/Qwen3.8-27B
tags:
- ternary
- 2-bit
- q2_0
- gguf
- llama-cpp
- qualcomm
- hexagon
- htp-v75
- npu
- arduino-ventuno-q
- qcs8275
- hybrid-attention
- gated-deltanet
- speculative-decoding
- mtp
- agentic
- tool-calling
- vision
- multimodal
- edge-ai
- prismml
- bonsai
---

# Ternary Bonsai 2.5 27B (Q2_0 + MTP + Vision + 4K/8K) for Arduino Ventuno Q NPU

> **English** | **[한국어 (Korean)](./README_ko.md)**
>
> Looking for smaller, ultra-fast models for the same board? See **[akamotaco/gemma-4-E2B-it-qat-ventunoq-npu](https://huggingface.co/akamotaco/gemma-4-E2B-it-qat-ventunoq-npu)** and **[akamotaco/gemma-4-E4B-it-qat-ventunoq-npu](https://huggingface.co/akamotaco/gemma-4-E4B-it-qat-ventunoq-npu)** (QNN W4A16, Vision/Video/Audio).

**Created using Bonsai by Prism ML.**

Hardware-verified **Qualcomm Hexagon HTP v75 (`QCS8275`)** NPU deployment package for Prism ML's Apache-2.0 **[Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)** (`27.36B` parameters, 2-bit ternary `Q2_0` + Hadamard rotation, hybrid Gated DeltaNet + Full Attention, Multi-Token Prediction draft head, and optional `0.47B` Vision Tower) running **all 65 layers on the Hexagon NPU** inside an **Arduino Ventuno Q** (`14 GiB` LPDDR5, `~12 W` total board power).

Includes the official verbatim Apache-2.0 GGUF weights + `mmproj-Q8_0`, custom **Hexagon HTP v75 HVX/HMX kernel & FastRPC safety patch** (`+285/-57` lines on upstream `ggml-org/llama.cpp@230c2d5`), verified Ventuno Q presets, a leak-safe launcher script, and the complete engineering devlog.

All benchmarks, accuracy checks, power (`ina232`), thermal (`thermal_zone*`), and memory leak audits below were measured directly on real **Arduino Ventuno Q** hardware (`Ubuntu 24.04 ARM64`, `Linux 6.8.0-1093-qcom`).

---

## Key Highlights (Measured on Arduino Ventuno Q)

| Workload / Benchmark | Stock Upstream `llama.cpp` / CPU | **This Package (v4 HTP v75)** | Speedup & Verification |
|---|---:|---:|---|
| **Prefill (`pp512`)** | `123.90 t/s` *(CPU `0.74 t/s`)* | **`145.40 tok/s`** | **+17.4%** vs upstream (**196× CPU**; beats Galaxy S26 Ultra `136.7 t/s`) |
| **Prefill (`pp2` / `pp4` / `pp8`)** | `4.01` / `4.67` / `10.39 t/s` | **`5.60`** / **`6.47`** / **`12.62 tok/s`** | **+40%** / **+38.5%** / **+21%** |
| **General / Korean Decode (`no-MTP`, 4K)** | *CPU `0.66 t/s`* | **`4.51 – 4.63 tok/s`** | **7.0× CPU** (`35.7 GB/s` sustained LPDDR5); 100% CPU-golden match |
| **Coding Decode (`MTP n_max=7`, 4K)** | `4.52 t/s` *(no-MTP)* | **`4.87 tok/s`** (`mean=3.88`) | **+7.7%** vs no-MTP (`n_max=1` `4.70 t/s`: **+31%** vs upstream `3.58 t/s`) |
| **Thinking Mode (`MTP n_max=7`, 4K)** | `4.49 t/s` *(no-MTP, `64.55s`)* | **`6.57 tok/s`** (`mean=5.30`, `44.44s`) | **1.45× real speedup (10.0× CPU)**; 287 tokens **100% byte-exact** |
| **Tool Calling JSON (`MTP n_max=7`, 4K)** | `4.51 t/s` *(no-MTP)* | **`9.09 tok/s`** (`acc=92.2%`, `mean=7.45`) | **2.01× real speedup (13.8× CPU)**; valid parallel `tool_calls` JSON |
| **Long Context 8K (`-c 8192`, `6,681` tok)** | — | **`133.43 tok/s`** prefill / **`3.93 tok/s`** decode | **100% PASS** Needle-in-a-Haystack (`EMERALD-7492-FALCON` verbatim) |
| **Vision + MTP (`mmproj-Q8_0`, CPU ViT)** | — | `25–43s` encode + **`4.41 – 4.45 tok/s`** decode | 100% exact math/matmul diagram & NYT 1969 OCR + Korean summary |
| **Board Telemetry & Reliability** | — | **`11.96 – 12.44 W`**, NSP **`38.6 – 40.8 °C`** | **`0 MB` ION leak** (`13 GiB → 13 GiB`), **`SEGFAULT_COUNT = 0`** |

---

## Repository Contents

| Path | Size | Description |
|---|---:|---|
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | `7.91 GB` | Official verbatim Apache-2.0 27B ternary `Q2_0` + `blk.64` MTP draft head from [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) |
| `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` | `629 MB` | Official verbatim Apache-2.0 `0.47B` Vision Tower (`mmproj-Q8_0`) from Prism ML |
| `patches/ventunoq_bonsai_27b_htp_v75.patch` | `28 KB` | Clean 8-file (`+285/-57`) patch on `ggml-org/llama.cpp@230c2d5` (MIT) |
| `runtime/run_bonsai_ventunoq.sh` | `6 KB` | Ventuno Q launcher (auto `-ts` split, single-`SIGTERM` ION-safe wrapper, `--mtp`, `--ctx`, `--vision`) |
| `presets/ventunoq-qcs8275.json` | `2 KB` | Verified QCS8275 runtime profiles & measured hardware metrics |
| `docs/DEVLOG.md` | `29 KB` | Full engineering devlog (kernel disassembly, profiling, accuracy tables, troubleshooting) |
| `LICENSE` / `NOTICE.txt` | `12 KB` | Verbatim Apache 2.0 license & upstream attribution notice from Prism ML |

> **Zero Qualcomm SDK Redistribution**: No Qualcomm Hexagon SDK binaries, headers, or `libggml-htp-v75.so` DSP binaries are redistributed in this repository. Follow the reproducible 5-minute build guide below using your own official Qualcomm Hexagon SDK 6.7.0.0 installation.

---

## Why `Q2_0` (7.91 GB) vs `PTQ1_0` (5.93 GB)? — Weight Format & Hardware Roofline

- **Exact Same 1.58-bit Ternary Weights**: Built from `Qwen/Qwen3.8-27B` (`FP16`, `53.8 GB`), Ternary Bonsai 2.5 27B stores strictly ternary weights **`{-1, 0, +1}`** (`log₂3 ≈ 1.585 bits/weight`) with group-128 FP16 scales in a blockwise Hadamard rotated basis.
  - **`PTQ1_0` (`1.76 bpw`, `5.93 GB`)** packs 5 trits per byte (Prism ML fork; no Hexagon HTP kernel yet).
  - **`Q2_0` (`~2.13 bpw`, `7.91 GB` incl. `blk.64` MTP head)** stores the **100% identical ternary weights** in standard 2-bit slots supported natively by upstream `llama.cpp` and `ggml-hexagon` on HTP v75.
- **Near-Roofline Performance on QCS8275**:
  - Single-token decode (`4.51–4.63 tok/s`) sustains **`35.7–36.6 GB/s`** across all 64 layers (~85–90% of QCS8275 LPDDR5-6400 practical sustained bandwidth).
  - Prefill (`145.40 tok/s`, microbenchmark **`19.16 TFLOPS`**) reaches ~80–85% of the single HMX v75 unit's practical W8A8 ceiling.
  - Implementing native `PTQ1_0` Hexagon kernels in the future would cut weight traffic by `~20%`, lifting the hardware ceiling to `~5.5+ tok/s` plain decode (`~6–11 tok/s` with MTP).

---

## What Our Patch (`ventunoq_bonsai_27b_htp_v75.patch`) Fixes & Optimizes

Built against upstream `ggml-org/llama.cpp@230c2d5` (`8 files changed, +285/-57 lines`):

1. **Ubuntu ARM64 FastRPC Fallback (`htp-drv.cpp`)**: Falls back to `dlopen("libcdsprpc.so.1")` on non-Android Linux (stock Ventuno Q ships `libcdsprpc.so.1` without an unversioned `libcdsprpc.so` symlink).
2. **Prebuilt / Single-Arch Build Mode (`CMakeLists.txt`)**: Adds `GGML_HEXAGON_ARCHS` (`v75`-only fast build) and `GGML_HEXAGON_PREBUILT_DIR` so ARM64 Linux hosts build `libggml-hexagon.so` natively against x64-built DSP artifacts.
3. **Zero-Leak FastRPC Emergency Guard (`ggml-hexagon.cpp`)**: Tracks active FastRPC sessions and cleanly runs `fastrpc_munmap` + `rpcmem_free` + `remote_handle64_close` if `mmap_buffers()` ever hits QCS8275's `~2.0 GiB/PD` IOVA ceiling — eliminating the `~7.2 GiB` kernel ION DMA-BUF leak on config errors.
4. **Multi-Buffered HVX DMA Pipeline (`matmul-hvx.c`)**: Activates pipelined async DMA prefetching (`n_pipe <= 16`) for `act_nrows <= 16` (`0` extra VTCM bytes; upstream left `(void) n_prefetch;` serial).
5. **Spill-Free Software-Pipelined `Q2_0` HVX `32×2` Kernel (`hvx-mm-kernels-tiled.h`)**: Eliminates inner-loop HVX register stack spilling (`allocframe(#0x180)`) and restores LLVM software pipelining — speeding up `Q2_0` `n=2` microbenchmark by **1.53×** (`1,022 → 670 us`).
6. **Zero-Multiply `vmux` HMX W8A8 `Q2_0` Rescaler (`hmx-mm-w8a8-kernels.h`)**: Replaces the slow v75 16-bit multiply rescaler with `Q6_Vb_vavg_VbVb_rnd` + `Q6_V_vmux_QVV` using `2.0f/127.0f` scaling (**+1 bit higher INT8 precision** and **+26%–32% faster HMX** up to **`19.16 TFLOPS`** on `m=4096, k=14336`).
7. **Runtime `GGML_HEXAGON_HMX_MIN_NROWS` Tuning (`htp-common.h`, `htp-kparams.cpp`)**: Allows switching HMX threshold at runtime (`GGML_HEXAGON_HMX_MIN_NROWS=3` accelerates `pp4` by **+38.5%**).

---

## Quickstart on Arduino Ventuno Q

### 1. Download This Repository on Ventuno Q
```bash
pip install -U huggingface_hub
hf download akamotaco/Ternary-Bonsai-2.5-27B-ventunoq-npu --local-dir ~/npu_work/bonsai_27b
```

### 2. Build Patched `llama.cpp` + `libggml-htp-v75.so` (One-Time Setup)
Obtain **Qualcomm Hexagon SDK 6.7.0.0** directly from Qualcomm under Qualcomm's license.

**Step 2A — Build `libggml-htp-v75.so` (Windows x64 Native or Linux x64):**
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 230c2d5
git apply /path/to/patches/ventunoq_bonsai_27b_htp_v75.patch

cmake -G Ninja -S ggml/src/ggml-hexagon/htp -B build_htp_v75 \
  -DDSP_VERSION=v75 \
  -DHEXAGON_SDK_ROOT="/path/to/Hexagon_SDK/6.7.0.0" \
  -DHEXAGON_TOOLS_ROOT="/path/to/Hexagon_SDK/6.7.0.0/tools/HEXAGON_Tools/19.0.04/Tools" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_htp_v75
```
Copy `build_htp_v75/libggml-htp-v75.so`, generated `htp_iface.h` & `htp_iface_stub.c`, and SDK `incs/` into `~/npu_work/bonsai_27b/hex_prebuilt/` on Ventuno Q. *(Alternatively, on Linux x64 with Docker you can cross-compile everything in one step using `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`.)*

**Step 2B — Build ARM64 Host Binaries Natively on Ventuno Q (~25s):**
```bash
cd ~/npu_work/bonsai_27b/llama.cpp
cmake -G Ninja -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HEXAGON=ON \
  -DGGML_HEXAGON_PREBUILT_DIR="$HOME/npu_work/bonsai_27b/hex_prebuilt" \
  -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
cmake --build build-cpu --target llama-server llama-cli llama-bench -j4
```

### 3. Run on Ventuno Q
```bash
chmod +x ~/npu_work/bonsai_27b/runtime/run_bonsai_ventunoq.sh

# General / multilingual OpenAI-compatible server (4.51 tok/s decode, 145 tok/s prefill, c=4096)
~/npu_work/bonsai_27b/runtime/run_bonsai_ventunoq.sh --mode server --mtp 0 --ctx 4096

# Coding / Thinking / Tool-Calling server with MTP (4.87 – 9.09 tok/s, c=4096)
~/npu_work/bonsai_27b/runtime/run_bonsai_ventunoq.sh --mode server --mtp 7 --ctx 4096

# Multimodal Vision + MTP server (mmproj-Q8_0 on CPU + 27B/MTP on HTP0..HTP3)
~/npu_work/bonsai_27b/runtime/run_bonsai_ventunoq.sh --mode server --mtp 7 --ctx 4096 --vision

# Long-context 8K server (133 tok/s 6.7K prefill, c=8192)
~/npu_work/bonsai_27b/runtime/run_bonsai_ventunoq.sh --mode server --mtp 0 --ctx 8192
```

> **Important Ventuno Q Operational Notes**:
> - **Graceful Shutdown**: Press `Ctrl+C` **once** and wait ~2 seconds. Never `kill -9` or double-signal `llama-server` (FastRPC needs clean `SIGTERM` teardown to release ION DMA-BUFs with `0 MB` leak). Our launcher script protects against accidental double `Ctrl+C`.
> - **MTP Tensor Split**: With `--mtp > 0`, the launcher uses `-ts 26,27,26,21` so `blk.64`, `output.weight`, and `h_nextn_dev` stay together on `HTP3`. Never use `-ot 'blk\.64\..*=HTP1'`.
> - **Vision Cap**: `--vision` automatically passes `--no-mmproj-offload --image-max-tokens 512` so multi-megapixel photos encode cleanly in `25–43s` on CPU without touching HTP IOVA limits.

---

## Board Power, Thermal & Memory Telemetry (Arduino Ventuno Q)

Measured via on-board `ina232`, `emc2305`, and QCS8275 `thermal_zone*` sensors:

| State | NSP Temp | DDR Temp | Board Power (`ina232`) | Fan (`emc2305`) | Available RAM |
|---|---:|---:|---:|---:|---:|
| Idle | `35.4 – 36.3 °C` | `36.3 – 36.5 °C` | `11.52 – 11.76 W` | `0 RPM` | `13 GiB` |
| Active 27B (`c=4096`, `MTP n_max=7`) | `38.4 – 39.0 °C` | `39.0 – 39.2 °C` | `11.96 W` | `2,754 RPM` | `4.9 GiB` |
| Active 27B + Vision (`mmproj-Q8_0` + `MTP`) | `38.6 – 40.5 °C` | `39.0 – 40.1 °C` | `12.04 – 12.32 W` | `2,784 RPM` | `3.9 – 4.4 GiB` |
| Sustained 6.7K Prefill (`c=8192`, 50s) | `40.3 – 40.8 °C` | `40.8 – 41.0 °C` | `12.44 W` | `2,760 RPM` | `4.9 GiB` |
| Post-Shutdown (Clean `SIGTERM`) | `37.8 °C` | `38.2 °C` | `11.16 W` | `2,764 RPM` | **`13 GiB` (`0 MB` leak)** |

---

## Attribution & License

- **Created using Bonsai by Prism ML.**
- **Model Weights (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`, `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf`)**: Copyright 2026-present **Prism ML, Inc.** ([prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)), redistributed unmodified under the **Apache 2.0 License** (see [LICENSE](./LICENSE) and [NOTICE.txt](./NOTICE.txt)).
- **Base Architecture**: Built from **Qwen3.8-27B**, Copyright 2026 **Alibaba Cloud** (Apache 2.0 License). The MTP draft head (`blk.64`) originates from Qwen3.8-27B via Unsloth's `UD-Q4_K_M` conversion (Apache 2.0) and was fine-tuned by Prism ML.
- **Inference Engine & Patch**: Based on **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (`230c2d5`, MIT License). The Ventuno Q HTP v75 kernel/FastRPC patch (`patches/ventunoq_bonsai_27b_htp_v75.patch`) and launcher (`runtime/run_bonsai_ventunoq.sh`) are released under MIT / Apache 2.0.
