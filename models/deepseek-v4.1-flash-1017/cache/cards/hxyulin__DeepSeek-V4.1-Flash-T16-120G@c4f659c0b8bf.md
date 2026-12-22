---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
tags:
  - deepseek
  - moe
  - quantization
  - trellis
  - t16
  - siphon
  - laminar
  - 1.7bit
pipeline_tag: text-generation
---

# DeepSeek-V4.1-Flash — T16-120G (`1.70 bpw` Data-Free Trellis + `T16-K3` DSpark MTP)

A **100% data-free**, domain-agnostic **`120.77 GiB`** (46 shards, including a **`3.11 GiB` `T16-K3` built-in `DSpark` MTP drafter**) quantization of **DeepSeek-V4.1-Flash (748B total, 40 layers, 384 routed experts/layer, top-6)** engineered for **single-GPU consumer hybrid serving (`32 GB RTX 5090 + 128 GB DDR5`)**, **Apple Silicon unified memory (`M5 Max / M3–M5 Ultra`)**, and **single-GPU 96–141 GB servers (`RTX PRO 6000` / `H200`)**, powered by [**Laminar**](https://github.com/hxyulin/laminar) and [**Siphon Engine**](https://github.com/hxyulin/siphon-engine).

---

## Highlights

- **100% Data-Free (Zero Calibration Bias)**: Beats Hessian/LDLQ and post-SwiGLU scale-distilled calibrated runs on strictly disjoint out-of-distribution text — zero overfitting across code, math, prose, JSON, and Chinese.
- **Lookup-Free Hardware-Native `T16` Trellis (`0 B` LUT on Disk, Exact `INT8`)**:
  - 10-bit tail-biting bitshift trellis (`S = 10`, `1,024` states, canonical odd multiplier `MUL = 0x9597`) in `H_256` Hadamard-rotated space (`group_shift = 8`, one `f16` scale per 256 weights).
  - Decodes on the fly into exact signed `int8` via 16-bit multiply + hardware byte-average (`__vavgu4 ^ 0x80` + `__dp4a` on CUDA, `vpavgb` + `vpdpbusd` on x86 AVX-512 VNNI, `vrhaddq_u8` + `vdotq_s32` on ARM NEON, L1 `half4` Quad LUT on Apple Metal) with **0 B register spills**.
- **Analytical Variance-Preserving Output-Gain Correction (`0.00 bpw` overhead)**:
  - Rescales each quantized projection by $g = \sqrt{\|W\|_F^2 / \langle Q, W \rangle}$ (`data-free-var`), restoring exact per-layer output variance across all 40 layers and cutting 40-layer ΔPPL by **74.7%** vs raw rounding.
- **Compact `T16-K3` Built-in `DSpark` MTP Drafter (`3.11 GiB`, `-4.25 GiB` vs NVFP4 MTP)**:
  - Reclaims **`+4.34 GiB` extra VRAM** on a 32 GB RTX 5090 for the GPU expert LRU cache (`13.38 → 17.72 GiB`, `42..69/384` slots/layer) while matching or beating the `7.36 GiB` NVFP4 MTP drafter in live speculative throughput (`+13%–15%` faster!).
- **Ultra-Compact Native NVFP4 KV Cache (`2.33 KiB/token` across all 40 layers)**:
  - **128K context fits in `0.29 GiB` VRAM**; **full 1M context fits in `2.33 GiB` VRAM**.

---

## Quantization Quality (40-Layer End-to-End Benchmarks)

All evaluations were measured end-to-end across all 40 layers directly from packed on-disk safetensors against the native **NVFP4 (`301.0 GiB`)** reference checkpoint on strictly disjoint out-of-distribution corpora:

| Variant | Total Disk GiB | MoE bpw | 512-tok OOD PPL | ΔPPL | Mean KL | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NVFP4 Reference** | 301.00 | 4.500 | 2.7990 | +0.0000 | 0.0000 | 100.00% | 100.00% |
| `t16-225gib-asym` *(256G tier)* | 220.60 | 3.160 | 2.9246 | +0.1256 | 0.0503 | 94.5% | 99.8% |
| `t16-167g-knapsack` *(192G tier)* | 166.80 | 2.340 | 2.8602 | +0.0612 | 0.0980 | 91.4% | 99.2% |
| `t16-137g-knapsack` *(32G+128G quality tier)* | 137.00 | 1.900 | 3.0548 | +0.2558 | 0.1242 | 91.4% | 99.4% |
| **`t16-120g` (this repo: `t16-124g` backbone + `T16-K3` MTP)** | **120.77** | **1.704** | **2.9991** | **+0.2001** | **0.1628** | **88.85%** | **98.24%** |
| `t16-102g-mac` *(stock 128 GiB Mac, 0 `sysctl`)* | 104.41 | 1.448 | 3.2567 | +0.4577 | 0.2429 | 86.1% | 96.7% |
| `t16-92g-pro` *(96 GB RTX PRO 6000 pure VRAM, w/ NVMe Engram)* | 94.92 | 1.298 | 3.4203 | +0.6213 | 0.3424 | 85.3% | 96.7% |

### 2,048-Token 6-Domain Evaluation (Code, Math, Systems, Prose, JSON, Chinese)

| Model | Total Disk GiB | PPL | ΔPPL | Mean KL | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| NVFP4 Reference | 301.00 | 27.8310 | +0.0000 | 0.0000 | 100.00% | 100.00% |
| **Packed `T16-120G`** | **120.77** | **31.5225** | **+3.6916** | **0.2267** | **74.74%** | **97.17%** |

### Live Capability Verification
- **12-Task Multi-Domain Sanity Suite (Math, Logic/CRT, Executable Python & Rust Code, Strict JSON Tool-Call/Extraction, Chinese & CS QA)**: **`12 / 12 PASS`**.
- **GPQA Diamond (25-Question PhD Science Slice, `max 1,536 tok/Q`)**: **`8 / 10` (`80.0%`)** on questions completing derivation within budget (`11 / 25` raw including responses truncated at 1,536 tokens).

---

## Live Serving Performance

### 1. Single Consumer GPU Hybrid: `1× RTX 5090 (32 GB) + Ryzen 9 9950X3D (128 GB DDR5)`
Measured live with Siphon Engine (`--lm-head int8`, Hybrid VRAM-LRU + Zero-Copy DDR5 `T16` AVX-512 VNNI+VBMI, CUDA Graphs, 4-warp split-KV NVFP4 attention, cached NVFP4 SWA ring, hybrid-adaptive `DSpark`):

| Workload | Prefill (`tok/s`) | Raw `--spec none` | `--spec dspark` *(adaptive)* | `--spec dspark+lookup` | `--spec lookup` |
|---|---:|---:|---:|---:|---:|
| **Prose** *(open-ended essay)* | `68.0` | `32.3–33.6 tok/s` | **`31.7 tok/s`** *(76% acc)* | **`32.7 tok/s`** | — |
| **Code** *(Rust SPSC ring buffer)* | `66.3` | `30.9–32.5 tok/s` | **`41.5 tok/s`** *(91% acc)* | **`39.2 tok/s`** | — |
| **Structured JSON** *(OpenAPI 3.1)* | `63.4` | **`35.7 tok/s`** | **`50.0 tok/s`** *(4.38 tok/rnd, 94% acc)* | **`45.7 tok/s`** | — |
| **Read-back / Refactoring** *(`pos=515–832`)* | **`85.0–93.1`** | **`39.7 tok/s`** | **`54.4 tok/s`** *(4.54 tok/rnd, 97% acc)* | **`50.4–51.9 tok/s`** *(6.05 tok/rnd)* | **`46.7 tok/s`** |

- **Cold load**: **`~4.2 s`** (`107.84 GiB` routed `T16` experts zero-copy `mmap`'d in DDR5 page cache, `0 B` duplicate heap RAM).
- **GPU expert cache**: `20.82 GiB` (`49..81/384` slots/layer) without drafter, or `17.72 GiB` (`42..69/384` slots/layer) with built-in `3.11 GiB` `T16-K3` `DSpark`.

### 2. Apple Silicon Metal 4: `Apple M5 Max (128 GiB Unified, 508.7 GB/s)`
Measured live end-to-end across **all 40 layers** on a **stock 128 GiB Mac** (default `107.5 GiB` Metal limit, **zero `sysctl`**, zero paging) using the companion `t16-102g-mac` (`104.41 GiB`, `97.76 GiB` zero-copy `mmap` + `0.69 GiB` INT8 head/norms + `3.11 GiB` `T16-K3` `DSpark`), powered by Laminar Metal 4 (`MTLDispatchTypeConcurrent`, 512 B `FP8_E4M3` constant-LUT GEMMs at `96.3%` peak bandwidth, parallel SIMD router + fused CSR, zero-barrier indexer, radix top-K, `T_TILE=8` INT8 LM head, 4-simdgroup split-KV NVFP4 attention):

| Workload (Live Full 40L, Stock 128 GiB Mac) | Prefill (`tok/s`) | Raw `--spec none` | `--spec dspark` | `--spec dspark+lookup` | `--spec lookup` |
|---|---:|---:|---:|---:|---:|
| **Prose** *(39-tok prompt)* | `48.7` | **`42.32 tok/s`** | **`60.04 tok/s`** *(2.44 tok/rnd)* | — | — |
| **Code** *(45-tok Rust SPSC)* | `53.3` | **`41.81 tok/s`** | **`78.36 tok/s`** *(3.97 tok/rnd)* | **`78.87 tok/s`** *(4.38 tok/rnd)* | — |
| **Structured JSON** *(48-tok OpenAPI)* | `52.7` | **`38.09 tok/s`** | **`64.61 tok/s`** *(3.53 tok/rnd)* | — | — |
| **Read-back** *(515-tok Rust refactor)* | **`101.0`** | **`39.03 tok/s`** | **`68.70 tok/s`** *(4.54 tok/rnd)* | **`96.94 tok/s`** *(14.11 tok/rnd)* | **`99.52 tok/s`** |

- On `192–512 GiB` Macs (M2/M3/M5 Ultra) or `128 GiB` Macs with `iogpu.wired_limit_mb` raised, this `120.77 GiB` (`t16-120g`) checkpoint runs at virtually identical bandwidth (`0.5765 ms/L` = **`43.4 tok/s` warm raw**, **`45.1 ms/round`** `T=5` verify + 3L `DSpark` draft).

> **Note on Engram tables**: This repository includes the quantized backbone, built-in `T16-K3` `DSpark` (`siphon-mtp-*.safetensors`), tokenizer, and `dsv41_quant.json` manifest. Siphon runs cleanly out of the box without the optional `~99 GiB` NVMe Engram tables (`engram-layer-1.safetensors`, `engram-layer-14.safetensors`); symlink them from `deepseek-ai/DeepSeek-V4.1-Flash-1017` if full Engram lookup is desired.

---

## Quick Start with Siphon Engine

```bash
# 1. Build Siphon Engine (CUDA on Linux or Metal on macOS)
git clone https://github.com/hxyulin/siphon-engine && cd siphon-engine
cargo build --release -p siphon-cli

# 2. Download this checkpoint (120.77 GiB, 46 shards)
hf download hxyulin/DeepSeek-V4.1-Flash-T16-120G --local-dir ./deepseek-v41-flash-t16-120g

# 3. Run live inference (auto-detects 32 GB VRAM + DDR5 hybrid mode or Apple Metal!)
# Fastest speculative decode (built-in T16-K3 DSpark + INT8 lm_head):
./target/release/siphon bench ./deepseek-v41-flash-t16-120g \
  --spec dspark --lm-head int8 --steps 256 \
  --prompt "<｜User｜>Write an O(n log n) longest increasing subsequence function in Rust.<｜Assistant｜></think>"

# Maximum raw decode speed without drafter (~20.8 GiB GPU expert LRU cache on 5090):
./target/release/siphon bench ./deepseek-v41-flash-t16-120g \
  --spec none --lm-head int8 --steps 256 \
  --prompt "<｜User｜>Explain how the Linux page cache interacts with mmap.<｜Assistant｜></think>"
```

---

## Reproducibility

Packed directly from `deepseek-ai/DeepSeek-V4.1-Flash-1017` in **6.4 minutes** (backbone) + **10 seconds** (`T16-K3` MTP repack) on a single RTX 5090 with zero calibration data:

```bash
siphon pack-dsv41 \
  --recipe t16-124g-knapsack \
  --output-gain-correction data-free-var \
  --mtp-t16 3 \
  /path/to/deepseek-v41-flash-nvfp4 \
  /path/to/deepseek-v41-flash-t16-120g
```

## Format Specification (`dsv41_quant.json`)
- **Codec**: `T16` (`t16_state_bits = 10`, `t16_mul = "0x9597"`, LSB-first circular bit-packing, `H_256` FWHT per 256-weight chunk)
- **Scale granularity**: `group_shift = 8` (one `f16` scale per 256 weights)
- **Output gain correction**: `data-free-var` ($g = \sqrt{\|W\|_F^2 / \langle Q, W \rangle}$ folded directly into `f16` scales)
- **MTP Drafter**: `mtp.0..2` routed experts quantized to `T16 K=3` (`3.11 GiB` across `siphon-mtp-{00,01,02}.safetensors`)
- **KV cache**: Native block-16 NVFP4 compressed KV (`720 B/tok` across KV-source layers `[2, 8, 14, 20]` + `1,664 B/tok` indexer K = `2.33 KiB/tok` total)
