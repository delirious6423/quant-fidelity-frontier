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
  - 1.6bit
pipeline_tag: text-generation
---

# DeepSeek-V4.1-Flash — T16-108G `S=12` (`1.59 bpw` Stock 128 GiB Mac Data-Free Gaussian Trellis + `S=12` `T16-K3` DSpark MTP)

A **100% data-free**, domain-agnostic **`107.33 GiB` disk / `105.7 GiB` wired** (46 shards, including a **`3.11 GiB` `S=12` `T16-K3` built-in `DSpark` MTP drafter**) quantization of **DeepSeek-V4.1-Flash (748B total, 40 layers, 384 routed experts/layer, top-6)** specifically sized to fit **stock 128 GiB Apple Silicon Macs with zero `sysctl` tweaks and 1M+ context headroom**—with a companion higher-quality **`120.58 GiB`** release at [**`hxyulin/DeepSeek-V4.1-Flash-T16-120G`**](https://huggingface.co/hxyulin/DeepSeek-V4.1-Flash-T16-120G)—engineered for **single-GPU consumer hybrid serving (`32 GB RTX 5090 + 128 GB DDR5`)**, **Apple Silicon unified memory (`M5 Max / M3–M5 Ultra`)**, and **single-GPU 96–141 GB servers (`RTX PRO 6000` / `H200`)**, powered by [**Laminar**](https://github.com/hxyulin/laminar) and [**Siphon Engine**](https://github.com/hxyulin/siphon-engine).

## Companion Repositories
- **Higher-quality 120G — [`hxyulin/DeepSeek-V4.1-Flash-T16-120G`](https://huggingface.co/hxyulin/DeepSeek-V4.1-Flash-T16-120G) (`t16-120g-s12`, `120.58 GiB`)**: 4,096-state `S=12` Gaussian iCDF trellis + 1-byte `UE4M4` scales + `7` additional `W2` layers (`L4, L13, L15, L19, L20, L21, L23`) upgraded `K3 → K4` + FP8 dense + `S=12` `T16-K3` `DSpark`. **512-tok OOD ΔPPL `+0.1594` (`-20.3%` vs prior `S=10` `120G`!), Mean KL `0.1484`, Top-1 `88.45%`, Top-5 `97.85%`.**
- **This repo (Stock 128 GiB Mac) — [`hxyulin/DeepSeek-V4.1-Flash-T16-108G`](https://huggingface.co/hxyulin/DeepSeek-V4.1-Flash-T16-108G) (`t16-102g-mac-s12-v2`, `107.33 GiB` disk / `105.7 GiB` wired)**: Stock 128 GiB Mac flagship (zero `sysctl`): `40/40` `K=3` + top-6 `W2` layers (`L6, L11, L16, L17, L18, L36`) upgraded `K3 → K4`, `S=12` Gaussian trellis, `UE4M4` scales, `INT8` embed, `L2..38` NVFP4 dense, native NVFP4 `lm_head` + `S=12` `DSpark` (`Top-1 86.50%`, `Top-5 96.09%`).

---

## Highlights

- **100% Data-Free (Zero Calibration Bias)**: Beats Hessian/LDLQ and post-SwiGLU scale-distilled calibrated runs on strictly disjoint out-of-distribution text — zero overfitting across code, math, prose, JSON, and Chinese.
- **Hardware-Native `S=12` Gaussian iCDF `T16` Trellis (`0 B` LUT on Disk, Exact `INT8`)**:
  - 12-bit tail-biting bitshift trellis (`S = 12`, `4,096` states, canonical odd multiplier `MUL = 0x9597`) with Gaussian iCDF codebook (`vpermi2b` / `__dp4a` on CUDA & x86 AVX-512 VBMI, `half4` L1 LUT on Apple Metal) in `H_256` Hadamard-rotated space (`group_shift = 8`, 1-byte `UE4M4` scale per 256 weights) with **0 B register spills**.
  - Built-in `32`-step circular warmup and `48`-step seam closure eliminate wrap-around artifacts across 256-weight blocks.
- **Analytical Variance-Preserving Output-Gain Correction (`0.00 bpw` overhead)**:
  - Rescales each quantized projection by $g = \sqrt{\|W\|_F^2 / \langle Q, W \rangle}$ (`data-free-var`), restoring exact per-layer output variance across all 40 layers and cutting 40-layer ΔPPL by **74.7%** vs raw rounding.
- **Compact `T16-K3` Built-in `DSpark` MTP Drafter (`3.11 GiB`, `-4.25 GiB` vs NVFP4 MTP)**:
  - Reclaims **`+4.34 GiB` extra VRAM** on a 32 GB RTX 5090 for the GPU expert LRU cache (`13.38 → 17.72 GiB`, `42..69/384` slots/layer) while matching or beating the `7.36 GiB` NVFP4 MTP drafter in live speculative throughput (`+13%–15%` faster!).
- **Ultra-Compact Native NVFP4 KV + Symmetric INT8 Indexer Cache (`1.52–2.33 KiB/token` across all 40 layers)**:
  - On Apple Silicon Metal, `index_k_i8` stores 128-dim indexer keys as per-row symmetric `int8` + `f16` scale (`130 B/latent` vs `256 B` BF16, `1.97×` smaller & `2×` lower indexer scan bandwidth) paired with `64K`-chunk linear growth past `65,536`: **512K context = `~0.76 GiB`**, **1M context = `~1.52 GiB`**, **2M context = `~3.04 GiB`** — fitting **512K–2M context 100% in RAM** on a stock 128 GiB Mac alongside `t16-102g-mac-s12`!
- **Metal GPU Expert SLRU/LFU Cache + Async NVMe Prefetcher (`--hybrid-vram-gb`)**:
  - Enables stock 128 GiB Macs (`107.52 GiB` wired cap, zero `sysctl`) to serve checkpoints larger than RAM (`124G` / `137G` / `167G` / `225G`) with zero OS swap via direct-to-unified-memory `F_NOCACHE` NVMe `pread` (`7.3–8.8 GB/s`) and Zipf-aware decaying-LFU eviction.

---

## Quantization Quality (40-Layer End-to-End Benchmarks)

All evaluations were measured end-to-end across all 40 layers directly from packed on-disk safetensors against the native **NVFP4 (`301.0 GiB`)** reference checkpoint on strictly disjoint out-of-distribution corpora:

| Variant | Total Disk GiB | MoE bpw | 512-tok OOD PPL | ΔPPL | Mean KL | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NVFP4 Reference** | 301.00 | 4.500 | 2.8564 | +0.0000 | 0.0000 | 100.00% | 100.00% |
| `t16-225gib-asym` *(256G tier, S=10)* | 220.60 | 3.160 | 2.9246 | +0.1256 | 0.0503 | 94.5% | 99.8% |
| `t16-167g-knapsack` *(192G tier, S=10)* | 166.80 | 2.340 | 2.8602 | +0.0612 | 0.0980 | 91.4% | 99.2% |
| **`t16-120g-s12` ([`T16-120G`](https://huggingface.co/hxyulin/DeepSeek-V4.1-Flash-T16-120G): `S=12` Gaussian + `UE4M4` + `+7` `K4` `W2` + `S=12` `DSpark`)** | **120.58** | **1.733** | **3.0158** | **+0.1594** | **0.1484** | **88.45%** | **97.85%** |
| `t16-137g-knapsack` *(legacy S=10 137G tier)* | 137.00 | 1.900 | 3.0548 | +0.2558 | 0.1242 | 91.4% | 99.4% |
| `t16-120g` *(legacy S=10 Bates-2)* | 120.77 | 1.704 | 2.9991 | +0.2001 | 0.1628 | 88.85% | 98.24% |
| **`t16-102g-mac-s12-v2` (This repo: stock 128 GiB Mac, `S=12` + `6× K4 W2`)** | **107.7** *(`105.7` wired)* | **1.587** | **3.4366** | **+0.5801** | **0.2282** | **86.50%** | **96.09%** |
| `t16-102g-mac-s12` *(stock 128 GiB Mac, `40/40 K=3` `S=12`)* | 105.74 *(`104.14` wired)* | 1.562 | 3.3622 | +0.5058 | 0.2218 | 85.91% | 96.67% |
| **`t16-92g-pro-s12` (NEW single-96GB-GPU RTX PRO 6000: `S=12` + `UE4M4` + `+7` `K3 W2` + FP8 dense)** | **94.74** *(`~91.9` VRAM)* | **1.325** | **3.3421** | **+0.4857** | **0.2856** | **84.93%** | **96.28%** |
| `t16-92g-pro` *(legacy S=10 single-96GB-GPU)* | 95.00 | 1.296 | 3.4208 | +0.5644 | 0.3223 | 85.52% | 97.06% |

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
Measured live with Siphon Engine (`--lm-head int8`, Hybrid VRAM-LRU + Zero-Copy DDR5 `T16` AVX-512 VNNI+VBMI2 `VPSHRDVW` 2-row multi-token kernels, 9950X3D CCD-spread block pinning, `m >= 32` cuBLASLt Tensor Core FP8 prefill GEMMs, `256`-tok hybrid prefill chunks, CUDA Graphs, 4-warp split-KV NVFP4 attention, cached NVFP4 SWA ring, hybrid-adaptive `DSpark`):

| Workload *(warm mmap, `28.38 GiB` peak VRAM, `77.3%` GPU hit, `91.4%` prefetch hit)* | Prefill (`tok/s`) | Raw `--spec none` | `--spec dspark` *(adaptive)* | `--spec dspark+lookup` |
|---|---:|---:|---:|---:|
| **Prose** *(open-ended essay)* | `86.4–150.5` | **`41.43 tok/s`** | **`57.68 tok/s`** | **`78.28–79.71 tok/s`** |
| **Code** *(Rust SPSC ring buffer)* | `106.6–174.3` | **`50.12 tok/s`** | **`71.85 tok/s`** | **`63.38–70.40 tok/s`** |
| **Structured JSON** *(OpenAPI 3.1)* | `115.3–146.8` | **`40.50 tok/s`** | `35.97–40.30 tok/s` | — |
| **Read-back / Refactoring** | **`174.7–261.7`** | **`44.08 tok/s`** | **`80.28 tok/s`** *(4.50 tok/rnd)* | **`139.31 tok/s`** *(10.50 tok/rnd)* |
| **Long Prefill (`1,526–3,038` tok)** | **`366.8–405.6`** *(2.30×)* | **`39.99–41.41 tok/s`** | **`46.78–48.77 tok/s`** *(3.00 tok/rnd)* | — |

- **`T16CpuPool` AVX-512 VNNI+VBMI2 (16T CCD-spread)**: `K=3` L3-hot **`143.17 GB/s`** (`2.16×`), `K=4` L3-hot **`192.47 GB/s`**, `K=3` DSpark-5 **`285.28 GB/s` effective** (`K=4` **`313.39 GB/s`**).
- **Cold load**: **`~4.2 s`** (`107.84 GiB` routed `T16` experts zero-copy `mmap`'d in DDR5 page cache, `0 B` duplicate heap RAM).
- **GPU expert cache**: `20.82 GiB` (`49..81/384` slots/layer) without drafter, or `17.72 GiB` (`42..69/384` slots/layer) with built-in `3.11 GiB` `T16-K3` `DSpark`.

### 2. Apple Silicon Metal 4: `Apple M5 Max (128 GiB Unified, 508.7 GB/s)`
Measured live end-to-end across **all 40 layers** on a **stock 128 GiB Mac** (default `107.5 GiB` Metal limit, **zero `sysctl`**, zero paging) using the companion `t16-102g-mac` (`104.41 GiB`, `97.76 GiB` zero-copy `mmap` + `0.69 GiB` INT8 head/norms + `3.11 GiB` `T16-K3` `DSpark`), powered by native **Metal 4 (`MTL4CommandQueue` / `MTL4ArgumentTable` / `MTLResidencySet`)** and Laminar Apple10 Neural Accelerator kernels (4-row `half4` FP8 GEMMs, 4-bucket `BM=64` `T16` prefill, `BK=128` `32Q` M4 NVFP4 attention, `R=2` GU + expert-parallel `R=4` W2 `T16` verify fast path, `fp16` `H_256` FWHT, macro-fused `mHC + RMSNorm`, fused `wq_b + RoPE` & `attn + inv_RoPE`, adaptive `K=7` `DSpark`):

| Workload (Live Full 40L, Stock 128 GiB Mac, 128 steps) | Raw `--spec none` | `--spec dspark` | `--spec dspark+lookup` |
|---|---:|---:|---:|
| **Prose** *(historical essay)* | **`41.5–42.9 tok/s`** | **`81.31 tok/s`** *(3.63 tok/rnd)* | — |
| **Structured JSON** *(OpenAPI 3.1 schema)* | **`38.1–41.8 tok/s`** | **`103.62 tok/s`** *(4.88 tok/rnd)* | — |
| **Code / Refactoring** *(515-tok Rust prompt)* | **`39.0–41.8 tok/s`** | **`120.62 tok/s`** *(6.05 tok/rnd)* | **`123.90 tok/s`** *(readback, 14.11 tok/rnd)* |

- **Flagship `t16-102g-mac-s12` (`105.74 GiB` disk, **40/40 layers at full `K=3`**, **4,096-state `S=12` Gaussian iCDF trellis + 32-step circular warmup + 48-step seam closure**, `UE4M4` 1-byte scales, `INT8` embed, `L2..38` `NVFP4` dense + native `NVFP4` `lm_head` + `2.87 GiB` `S=12` `T16-K3` `DSpark`, **`104.14 GiB` wired** — `3.38 GiB` under stock 128 GiB Mac `107.52 GiB` limit with zero `sysctl`, leaving full headroom for **512K–2M context** with `index_k_i8`)**:
  - **Apples-to-Apples OOD PPL vs `v3` (`S=10` Bates-2) at identical `101.20 GiB` backbone size (`0.000 bpw` overhead)** *(no Engram)*:
    - `ood_corpus.txt` *(970 pos)*: **`12.7348`** (`NLL=2.54434`) vs `v3` `14.3664` (**`-0.1206` NLL / `-11.4%` PPL!**)
    - `default_ood.txt` *(1,517 pos)*: **`5.4924`** (`NLL=1.70337`) vs `v3` `5.6274` (**`-0.0243` NLL / `-2.4%` PPL!**)
    - `ood_corpus2.txt` *(1,713 pos)*: **`5.8203`** (`NLL=1.76135`) vs `v3` `6.1373` (**`-0.0530` NLL / `-5.2%` PPL!**)
  - **Apples-to-Apples OOD PPL vs `301 GiB` NVFP4 Reference** *(with Engram, 4,203 total OOD tokens)*:
    - `ood_corpus.txt`: **`4.6116`** vs NVFP4 `3.9662` (`+0.645` PPL at **`2.85×` smaller** size!)
    - `default_ood.txt`: **`2.8298`** vs NVFP4 `2.3640` (`+0.466` PPL)
    - `ood_corpus2.txt`: **`3.2945`** vs NVFP4 `2.8823` (`+0.412` PPL)
  - **Live M5 Max Speed (`s12`, stock 128 GiB Mac, zero `sysctl`, `104.14 GiB` wired)**:
    - Single-stream (`B=1`, 192 tok): Raw `--spec none` **`42.1–42.7 tok/s`** (`22.9 ms` GPU, `0.02 ms` host overhead); `--spec dspark` **Prose `43.8–45.9 tok/s`**, **JSON `54.4 tok/s`** (`5.46 tok/rnd`), **Code `65.5 tok/s`** (`5.62 tok/rnd`, `83.5%` accept), **Readback `64.2 tok/s`** (`6.82 tok/rnd`, `89.6%` accept; `59.6 tok/s` @ `7.64 tok/rnd` with `dspark+lookup`).
    - 2.76K Prefill (`2,760` tok): **`364.2 tok/s`** (`7.58 s`).
    - Batched Decode (`--kv nvfp4`): **`B=4`: `118.9 tok/s`** (`29.7/stream`) | **`B=8`: `148.0 tok/s`** (`18.5/stream`) | **`B=16`: `196.6 tok/s`** (`12.3/stream`).
    - Multi-domain capability validation (no Engram, `DSpark`): passes arithmetic, CRT (`<think>`), Vieta algebra, probability, logic deduction, executable Python `LRUCache`, compiled+tested Rust `lower_bound`, strict JSON extraction, Chinese technical QA (`637` CJK chars, 0 repetition), and 4K-token Needle-in-a-Haystack (`10/12` on Mac without Engram; `merge_intervals` also passes first-try with Engram on Talos, avg **`54.8 tok/s`** decode).
  - **Live RTX 5090 + 9950X3D Hybrid Speed (`s12`, AVX-512 VBMI `vpermi2b` LUT, `20.60 GiB` GPU cache `80/384` slots/L + `2.92 GiB` `S=12` DSpark + `4.00 GiB` Engram LRU)**:
    - **Prose**: Raw **`45.74 tok/s`** | `DSpark` **`48.95 tok/s`** (`2.27 tok/rnd`).
    - **Code**: Raw **`45.39 tok/s`** | `DSpark` **`62.09 tok/s`** (`3.53 tok/rnd`) | `DSpark+Lookup` **`65.83 tok/s`** (`4.38 tok/rnd`).
    - **Readback / Refactoring**: Raw **`48.57 tok/s`** | `DSpark` **`85.70 tok/s`** (`5.77 tok/rnd`) | `DSpark+Lookup` **`93.13 tok/s`** (`7.06 tok/rnd`, `270.9 tok/s` prefill).
- **Metal GPU Expert SLRU/LFU Cache (`--hybrid-vram-gb 86`) on `124G` (`119 GiB`) under Stock `107.5 GiB` Mac Limit**:
  - Loads in `< 2 s` at `93.51 GiB` wired (`12,240/15,360` slots, `0 B` swap); cold-start 63-tok decode `11.59 tok/s` plain (`~32 tok/s` warm GPU compute) and `17.07 tok/s` with DSpark (`7.3–8.8 GB/s` direct `F_NOCACHE` NVMe fill).
- **Zero-Disk Remote HTTP Streaming (`--model http://<host>:<port>`)**: Siphon streams `.safetensors` shards directly from a remote Linux/NAS host (e.g. over 40G Thunderbolt 4 / 10GbE) into Unified Memory `MetalBuffer`s at wire speed (`0.71 GB/s` over USB4/TB4) with **0 B written to local SSD**.
- **Prefill (2,048–2,063 tokens, chunk = 1,024)**: **`634.0 tok/s`** pure GPU steady-state (`662.6 tok/s` first 1K chunk, `607.8 tok/s` second 1K chunk) / **`506.8 tok/s`** cold wall-clock (`471.6 tok/s` on `v2` w/ +6 `K=3` layers).
- **Batched Multi-Stream Decode (`128`-tok prompt, single concurrent `MTL4` command buffer + macro-fusions)**:
  - `B = 2`: **`77.0 tok/s`** | `B = 4`: **`131.3 tok/s`** | `B = 8`: **`168.3 tok/s`** | `B = 16`: **`237.7 tok/s`** | `B = 32`: **`390.1 tok/s`** | **`B = 64`: `528.3 tok/s` aggregate** (`0.33 GiB` total KV + scratch).
- On `192–512 GiB` Macs (M2/M3/M5 Ultra) or `128 GiB` Macs with `iogpu.wired_limit_mb` raised, this `120.77 GiB` (`t16-120g`) checkpoint runs at virtually identical bandwidth (`0.576 ms/L` = **`43.4 tok/s` warm raw**, `40.9 ms` `T=6` / `44.2 ms` `T=7` verify).

> **Note on Engram tables**: This repository includes the quantized backbone, built-in `S=12` `T16-K3` `DSpark` (`mtp.0..2` packed inside `model-00044..00046-of-00046.safetensors`), tokenizer, and `dsv41_quant.json` manifest. Siphon runs cleanly out of the box without the optional `~99 GiB` NVMe Engram tables (`engram-layer-1.safetensors`, `engram-layer-14.safetensors`); symlink them from `deepseek-ai/DeepSeek-V4.1-Flash-1017` if full Engram lookup is desired.

---

## Quick Start with Siphon Engine

```bash
# 1. Build Siphon Engine (CUDA on Linux or Metal on macOS)
git clone https://github.com/hxyulin/siphon-engine && cd siphon-engine
cargo build --release -p siphon-cli

# 2. Download the 108G checkpoint (stock 128 GiB Mac, zero sysctl, 105.7 GiB wired):
hf download hxyulin/DeepSeek-V4.1-Flash-T16-108G --local-dir ./deepseek-v41-flash-t16-108g-mac-s12

#    (For 192G+ Mac or RTX 5090 + 128G DDR5, see the higher-quality 120G repo:)
# hf download hxyulin/DeepSeek-V4.1-Flash-T16-120G --local-dir ./deepseek-v41-flash-t16-120g-s12

# 3. Run live inference on Apple Metal or CUDA (auto-detected!):
# Fastest speculative decode (built-in S=12 T16-K3 DSpark):
./target/release/siphon bench ./deepseek-v41-flash-t16-108g-mac-s12 \
  --spec dspark --steps 256 \
  --prompt "<｜User｜>Write an O(n log n) longest increasing subsequence function in Rust.<｜Assistant｜></think>"

# Maximum raw decode speed without drafter:
./target/release/siphon bench ./deepseek-v41-flash-t16-108g-mac-s12 \
  --spec none --steps 256 \
  --prompt "<｜User｜>Explain how the Linux page cache interacts with mmap.<｜Assistant｜></think>"
```

---

## Reproducibility

Packed directly from `deepseek-ai/DeepSeek-V4.1-Flash-1017` on a single RTX 5090 with **zero calibration data**:

```bash
# `T16-120G` (`120.58 GiB`):
siphon pack-dsv41 \
  --recipe t16-120g-s12 \
  --output-gain-correction data-free-var \
  --mtp-t16 3 \
  /path/to/deepseek-v41-flash-nvfp4 \
  /path/to/deepseek-v41-flash-t16-120g-s12

# `T16-108G` (`107.33 GiB` stock-128G-Mac):
siphon pack-dsv41 \
  --recipe t16-102g-mac-s12-v2 \
  --output-gain-correction data-free-var \
  --mtp-t16 3 \
  /path/to/deepseek-v41-flash-nvfp4 \
  /path/to/deepseek-v41-flash-t16-108g-mac-s12
```

## Format Specification (`dsv41_quant.json`)
- **Codec**: `T16` (`S = 12` Gaussian iCDF codebook for `K ∈ {2,3,4}` / `S = 10` Gaussian for `K ≥ 5`, `t16_mul = "0x9597"`, LSB-first circular bit-packing, `H_256` FWHT per 256-weight chunk)
- **Scale granularity**: `group_shift = 8` (1-byte `UE4M4` scale per 256 weights)
- **Output gain correction**: `data-free-var` ($g = \sqrt{\|W\|_F^2 / \langle Q, W \rangle}$ folded directly into per-group scales)
- **MTP Drafter**: `mtp.0..2` routed experts quantized to `S=12` `T16 K=3` (packed inside `model-00044..00046-of-00046.safetensors`)
- **KV cache**: Native block-16 NVFP4 compressed KV (`720 B/tok` across KV-source layers `[2, 8, 14, 20]` + `1,664 B/tok` BF16 or `832 B/tok` `index_k_i8` indexer K = `1.52–2.33 KiB/tok` total)
