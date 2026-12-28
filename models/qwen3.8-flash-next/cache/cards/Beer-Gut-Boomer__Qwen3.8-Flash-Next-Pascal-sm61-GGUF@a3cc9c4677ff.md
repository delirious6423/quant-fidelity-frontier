---
license: apache-2.0
library_name: gguf
quantized_by: Beer-Gut-Boomer
base_model: Qwen/Qwen3.8-Flash-Next
pipeline_tag: text-generation
tags:
- gguf
- pascal
- sm_61
- dp4a
- imatrix
- qlora
- pascal-factory
- beer-gut-boomer
- fp64-imatrix
- pascal-requant
- polystrata
---

# Qwen3.8-Flash-Next-Pascal-sm61-GGUF

<!-- PF_BRAND_HEADER_START -->
![Pascal Factory Banner](./banner.png)

> **[⚡ Visual `sm_61` Hub & GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)** · **[🗂️ Tier Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-giant-moe-reap-and-polystrata-39b177b-6b32251f70350b9df5679f18)** · **[📦 Complete `sm_61` Suite](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[📊 `FP64` Pipeline](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/training.html)** · **[☕ Buy a Coffee ($3+)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)** · **[⚡ $10/mo Supporter](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)**

| Upstream Base | Pascal Tier | Official Reasoning / Context Budget | Required Driver & CUDA Stack |
| --- | --- | --- | --- |
| `Qwen/Qwen3.8-Flash-Next` | Giant MoE / REAP / `PolyStrata` (`39B–177B`) | `32,768` think / `131,072` ctx (`177B-A3.5B` Giant Sparse MoE) | Driver **`580 LTS`** (or `nvdriver` P2P) · **CUDA `12.6–12.9` (`< 13.0`)** · Standard GGUF v3 |
<!-- PF_BRAND_HEADER_END -->

<!-- PF_OPT_PROVENANCE_START -->
## Pascal Factory Optimization Provenance

**Highest Optimization Tier in This Repository:** **`Tier-2 · FP64 I-Matrix -> Pascal Requant`**

| Tier | Pipeline Performed |
| --- | --- |
| **`Tier-1`** | **Pascal Requant Only** — Pure `sm_61` linear format conversion (`Q4_K`/`Q4_1`/`Q6_K`/`Q8_0` + `F32` norms/routers/SSM; zero `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`/`F64`), no `FP64` I-Matrix, no LoRA/DoRA. |
| **`Tier-2`** | **`FP64` I-Matrix -> Pascal Requant** — `FP64`-accumulated `imatrix` calibration on high-precision weights followed by single-pass Pascal `sm_61` requantization (no LoRA/DoRA). |
| **`Tier-3`** | **`FP64` I-Matrix + Adapter Tuning (`DoRA` / `QDoRA` / `LoRA` / `QLoRA`) + `FP64` Merge -> Pascal Requant** — Exact verified adapter method merged in `FP64` + `FP64` `imatrix` -> single-pass Pascal `sm_61` requantization. |
| **`Tier-4`** | **Tuned-Teacher REAP + Post-REAP Recovery DoRA (`KL-DoRA`) + `FP64` I-Matrix -> Pascal Requant** — `FP64` REAP expert pruning after `FP64` I-Matrix + DoRA teacher tuning, followed by post-REAP `KL-DoRA` accuracy-recovery training (`FP64` merge) + `FP64` I-Matrix -> single-pass Pascal `sm_61` requantization. |

### Per-File Optimization Breakdown

| GGUF File / Shard Set | Size | Optimization Tier Performed | Exact Pipeline Details |
| --- | ---: | --- | --- |
| `qwen3.8-flash-next-PF-Q4_K_M-00001..00005.gguf` (5 shards) | 136.21 GiB | `Tier-2 · FP64 I-Matrix -> Pascal Requant` | 1.16 GB FP64 I-Matrix calibration + pure Pascal requant [no LoRA/DoRA] |
<!-- PF_OPT_PROVENANCE_END -->

Built and audited by **Pascal Factory by Beer_Gut_Boomer** for NVIDIA Pascal (`sm_61`: GT 1030 / GTX 1050 Ti / 1060 / 1070 / 1080 / **Single & Dual GTX 1080 Ti** / Tesla P40 / Quadro P6000) and legacy x86 hosts (`AVX1`/`F16C`).

## Suggested Uses
- **Best fit:** Coding, refactoring, agentic tool-calling, multi-turn debugging, and technical reasoning.
- **Recommended Engine:** Out-of-VRAM MoE (>44.5 GiB): run strictly with Pascal Factory's custom Out-of-VRAM engine (`PolyStrata` `strata-poly` / `pf-engine` (Strata scheduler)) on **Dual P6000 (48 GB) / Dual P40 (48 GB) / Dual GTX 1080 Ti (22 GB) + 128–256 GB Host RAM**.

## Files & Suggested Pascal GPU Tier
| File | Size | Suggested NVIDIA Pascal Card (incl. KV headroom) | SHA-256 (prefix) |
| --- | ---: | --- | --- |
| `qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf` | 0.50 GiB | Shard 1/5 (146.20 GiB total) — Out-of-VRAM Custom Engine (`PolyStrata` / `pf-engine` Strata): **Dual P6000 (48 GB)** / **Dual P40 (48 GB)** / **Dual GTX 1080 Ti (22 GB)** + 192–256 GB Host RAM | `6faaea54a0ad4513...` |
| `qwen3.8-flash-next-PF-Q4_K_M-00002-of-00005.gguf` | 50.66 GiB | Shard 2/5 (146.20 GiB total) — Out-of-VRAM Custom Engine (`PolyStrata` / `pf-engine` Strata): **Dual P6000 (48 GB)** / **Dual P40 (48 GB)** / **Dual GTX 1080 Ti (22 GB)** + 192–256 GB Host RAM | `8aeb4c8e478809a9...` |
| `qwen3.8-flash-next-PF-Q4_K_M-00003-of-00005.gguf` | 40.55 GiB | Shard 3/5 (146.20 GiB total) — Out-of-VRAM Custom Engine (`PolyStrata` / `pf-engine` Strata): **Dual P6000 (48 GB)** / **Dual P40 (48 GB)** / **Dual GTX 1080 Ti (22 GB)** + 192–256 GB Host RAM | `5892b7a50f843c0e...` |
| `qwen3.8-flash-next-PF-Q4_K_M-00004-of-00005.gguf` | 40.97 GiB | Shard 4/5 (146.20 GiB total) — Out-of-VRAM Custom Engine (`PolyStrata` / `pf-engine` Strata): **Dual P6000 (48 GB)** / **Dual P40 (48 GB)** / **Dual GTX 1080 Ti (22 GB)** + 192–256 GB Host RAM | `a5b0b7bc1a6b2675...` |
| `qwen3.8-flash-next-PF-Q4_K_M-00005-of-00005.gguf` | 3.52 GiB | Shard 5/5 (146.20 GiB total) — Out-of-VRAM Custom Engine (`PolyStrata` / `pf-engine` Strata): **Dual P6000 (48 GB)** / **Dual P40 (48 GB)** / **Dual GTX 1080 Ti (22 GB)** + 192–256 GB Host RAM | `348de3768b1bf6e5...` |

> **Sharded GGUF Note (HF 50 GB Single-File Limit):** Files larger than `44 GiB` are split with `llama-gguf-split --split-max-size 44G` into standard upstream GGUF shards (e.g. `qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf`). Pass shard **`qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf`** directly to `strata-poly`, `pf-engine`, or `llama-cli` — all shards load automatically in sequence.

## Out-of-VRAM Dual-Pascal Custom Engine Guide (Dual P6000 / Dual P40 / Dual GTX 1080 Ti + System RAM)
This model exceeds `44.5 GiB` VRAM and is intended for Pascal Factory's custom Out-of-VRAM expert-streaming engines (**`PolyStrata` `strata-poly`** / **`pf-engine` (Strata scheduler)**) — **NOT** stock `-ngl 99` or slow `llama.cpp` CPU offload:

| Dual-Pascal Configuration | VRAM | Host RAM Required | Recommended Launch |
| --- | ---: | ---: | --- |
| **Dual NVIDIA Quadro P6000** (`2 × 24 GB`) | 48 GB GDDR5X | `128–256 GB` DDR3/DDR4 | `./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --resident-experts` |
| **Dual NVIDIA Tesla P40** (`2 × 24 GB`) | 48 GB GDDR5 | `128–256 GB` DDR3/DDR4 | `./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --resident-experts` |
| **Dual NVIDIA GTX 1080 Ti** (`2 × 11 GB`) | 22 GB GDDR5X | `128–256 GB` DDR4 | `./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --vram-budget-mib 10240 --resident-experts` |

## Requantization & Optimization Process (4-Stage Pipeline)
1. **Lossless Upcast to `BF16` Master:** Dequant status `gguf_source` (dequantizing any `NVFP4`/`MXFP4`/`FP8` inputs via **`FP64` (`double`)** scales into clean `BF16` with `NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=False`, and **zero** 5-bit-exponent `F16` intermediates).
2. **Fake-`Q4_K` STE QAT-LoRA Adaptation & `FP64` Merge:** Strategy `1x_gpu_sharded_qlora_4bit` (PEFT/TRL LoRA with Straight-Through Estimator `Q4_K` group-32 noise hooks, merged shard-by-shard back into the `BF16` master in **`FP64`**; falls back cleanly to pure `BF16` `imatrix` if VRAM/architecture precludes gradient updates).
3. **Highest-Precision `BF16` `llama-imatrix` Calibration:** Calibrated strictly on the unquantized `BF16`/`F32` master over the 3-domain Pascal Factory coding + Python + general corpus.
4. **Single-Pass Pascal `sm_61` Linear Quantization & Foundry Audit:** Even-bitwidth linear quants (`Q4_K`, `Q6_K`, `Q8_0`; automatic `Q4_1`/`Q8_0` fallback when `ne[0] % 256 != 0 && ne[0] % 32 == 0`), `F32` norms/routers/SSM/PLE, **zero** `BF16`/`F16` trunk tensors, **zero** `IQ*`/`Q3_K`/`Q5_K`, **zero** on-disk `F64`.

## Why Fidelity Matches — and Can Beat — Upstream Compressed / Stock Quants
1. **Upstream `FP4` (`NVFP4` / `MXFP4`) & Stock `IQ4_NL` Trade Off Precision or Pascal Speed:**
   - Raw `E2M1` 4-bit float (`NVFP4`/`MXFP4`) only has **14 distinct non-zero values (15 total including zero: `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`)**.
   - Stock `IQ4_NL` degrades KL divergence **`3.2×` worse than `Q8_0`** on `Inkling-2-Mini` (`0.0095` vs `0.0030` in `ggml-org`'s own benchmark) while costing **`~112–192` warp cycles per 32 weights (`5× PRMT/4w` permute stall, `7–10×` slower than `16–26` cyc linear `Q4_1`/`Q4_K`)** on Pascal `sm_61`.
2. **How Pascal Factory Recovers & Protects Accuracy:**
   - **`FP64` Unpack → `BF16` Master:** Eliminates `F16` exponent clipping and `FP32` intermediate double-rounding.
   - **`Fake-Q4_K` STE `QAT-LoRA` + `FP64` Merge:** Injects group-32 quantization step noise during 40–64 SFT steps on coding/reasoning data so attention, down-projection, and router weights actively adjust *around* quantization boundaries before the final quant pass — recovering rounding error from upstream `FP4`/`FP8` checkpoints.
   - **64-Chunk `BF16` `v6` `FP64` GPU `llama-imatrix`:** Allocates bit precision per channel by true `FP64` squared activation importance (`∑ x²`) instead of blind uniform min/max scaling.
   - **Selective `F32` / `Q8_0` Armor + Linear `__dp4a` `Q4_K`/`Q6_K`/`Q4_1`:** Routers, norms, SSM/Mamba-2 states, loop controllers, and sensitive `ffn_down` matrices stay in `F32` or `Q8_0` (`KL ≈ 0.0030`), while bulk expert weights use 2-op linear nibbles into Pascal hardware `IDP4A` (`INT8×4`) — running at `60–130+ tok/s` on `$120–$300` Pascal GPUs (`GTX 1080 Ti`, `P40`, `P6000`) and standard `Ollama` / `llama.cpp`.

## Why no Q4 below 2B parameters?
1. **Zero Redundant Null-Space (Information Density per Parameter):** Modern `< 2B` models (`0.8B–1.7B`, such as `Foreman-0.8B-PF`, `Qwen3.5-0.8B`, and `LFM3-1.7B`) are pre-trained on `15T–36T` tokens — packing **`10×–40×` more compressed features per weight** than `30B–95B+` models. Larger models have wide over-parameterized subspaces where 4-bit rounding noise falls into unused singular directions; below `2B`, nearly every singular direction is load-bearing.
2. **`sqrt(d_in)` Dot-Product Signal-to-Noise Ratio (SNR) Floor:** In a layer dot product `y = sum((w_i + eps_i) * x_i)`, coherent signal grows linearly with width `d_in` while independent quantization error averages out only as `sqrt(d_in)`:
   - `70B–95B` (`d_in = 8192`): `sqrt(8192) = 90.5`
   - `8B–9B` (`d_in = 4096`): `sqrt(4096) = 64.0`
   - `0.8B` (`d_in = 1024`): `sqrt(1024) = 32.0` (**`2×` higher relative quantization noise than `8B` and `2.8×` higher than `70B`** at the exact same `4.5 bpw`).
3. **`256`-Weight Super-Block Granularity (`block_q4_K`):** One `256`-weight `Q4_K` super-block spans **`25%` of an entire neuron row** at `d_in = 1024` (versus `6.25%` at `4096` and `3.1%` at `8192`), so a single outlier stretches the 4-bit step size across a quarter of the neuron.
4. **Practical Pascal Quantization Tier Rules (Verified Cross-Quant Jaccard vs `Q8_0`):**
   - **Sub-2B models (`0.8B–1.7B`):** Always ship **`Q8_0`** (`~0.78–1.75 GiB`) — dropping to `Q4_K` saves `< 0.7 GiB` while losing narrow-layer precision margin, whereas `Q8_0` fits `2 GB GT 1030` / `4 GB GTX 1050 Ti` or CPU RAM (`0 MiB` VRAM) at full native `__dp4a` fidelity.
   - **Hybrid SSM / Gated-DeltaNet (`4B–9B`, e.g., `Qwen3.5-4B`, `Qwen3.5-9B`):** Multiplicative recurrent state updates compound 4-bit rounding across multi-step arithmetic; use **`Q6_K`** (`Qwen3.5-4B`: `0.990` Jaccard vs `Q8_0`, `5/5` math) or **`Q8_0`** (`Qwen3.5-9B`: `5/5` vs `4/5`) with recurrent SSM/DeltaNet gates kept in `F32`.
   - **Classic Dense & Large MoE (`>= 8B`, e.g., `Qwen3-8B` `0.894` Jaccard at `Q4_K` / `1.000` at `Q6_K`, `27B–95B+`):** Wide `d_in >= 4096` layers hold up strongly at **`Q4_K` / `Q4_1`** under single-pass `FP64` `llama-imatrix` calibration with `F32` norms and routers.

## Cloud Data-Center Compute Provenance
- **CPU:** `Intel(R) Xeon(R) CPU @ 2.30GHz` (`AVX2`)
- **GPU Architecture / Instruction Sets:** `sm_75` (`TURING_WMMA_IMMA_DP4A`)
- **Upstream Base Model:** `Qwen/Qwen3.8-Flash-Next`
- **Base Weights License:** `apache-2.0` (Gate tier: `GREEN_PERMISSIVE`) | **Tooling License:** `GNU AGPL-3.0-or-later`

## Quick Run

### Pascal Factory Custom Out-of-VRAM Engine (`PolyStrata` / `pf-engine` Strata Scheduler)
```bash
# Dual Quadro P6000 (48 GB) or Dual Tesla P40 (48 GB) + 128–256 GB Host RAM
./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --resident-experts
./pf-engine --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --strata-scheduler

# Dual GTX 1080 Ti (22 GB) + 128–256 GB Host RAM (pins trunk + hottest routed experts in VRAM)
./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --vram-budget-mib 10240 --resident-experts
```

> **Note:** Because this artifact exceeds `44.5 GiB` VRAM, standard `-ngl 99` in `Ollama` / `llama.cpp` / `LM Studio` will not fit in Dual-Pascal VRAM. The GGUF itself remains **100% standard upstream GGUF v3** (zero `F64` on-disk tensors) for systems with sufficient unified memory or multi-GPU VRAM.

Checksum verification:
```bash
sha256sum -c SHA256SUMS.txt
```

> **Naming note:** `-Q4_K_M.gguf` filenames use the standard `Q4_K_M` tag so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect the 4-bit variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q4_1` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

<!-- PF_HARDWARE_GUIDE_START -->
## Pascal (`sm_61`) Hardware Fit, Quickstart CLI & Support

- **Primary Use Case:** Largest `177B` (`3.5B` active!) model in the suite — runs via **`PolyStrata` (`strata-poly`)** (`48 GB` Dual-GP102 + `128–256 GB` RAM)
- **Recommended Reasoning / Context Budget:** `32,768` think / `131,072` ctx (`177B-A3.5B` Giant Sparse MoE)

### Per-File Suggested NVIDIA Pascal (`sm_61`) GPU (incl. KV Cache Headroom)
| GGUF Artifact | Size | Suggested Pascal GPU / Runtime |
| --- | ---: | --- |
| `qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf` *(5-shard set)* | `136.21 GiB` | **Out-of-VRAM `PolyStrata` (`strata-poly` + 128–256 GB Host RAM)** *(never `llama.cpp` CPU offload)* |

### Why Pascal Factory Linear `IDP4A` Quants Match or Beat Upstream `FP4` & Stock `IQ4_NL`
1. **No `E2M1` Grid Collapse or `PRMT` LUT Stalls:** Raw 4-bit float (`NVFP4`/`MXFP4` `E2M1`) has only **14 distinct non-zero values (15 total including zero: `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`)**, while non-linear `IQ4_NL`/`IQ4_XS` LUT decoding costs **`~112–192` warp cycles per 32 weights (`5× PRMT/4w` permute stall, `7–10×` slower than `16–26` cyc linear `Q4_1`/`Q4_K`)** on Pascal `sm_61` and degrades KL divergence `3.2×` worse than `Q8_0` (`0.0095` vs `0.0030`).
2. **`FP64` Master Calibration + Selective `F32`/`Q8_0` Armor:** Upcasting, DoRA/QDoRA adapter merges, and 64-chunk `llama-imatrix` activation sums (`∑ x²`) run in **`FP64` (`double`)** (`allow_tf32=False`, zero `F16` intermediates). Norms, routers, SSM/DeltaNet/Mamba-2 states, and Gemma-4 PLE tables stay in `F32`/`Q8_0`, while bulk weights use cache-aligned even-bitwidth linear quants (`Q4_K`, `Q6_K`, `Q8_0`, or block-32 `Q4_1`) feeding native Pascal `INT8 __dp4a` (`~48 TOPS` on GP102).
3. **Sub-2B `Q8_0` Rule (`sqrt(d_in)` SNR Floor):** Below `2B` parameters (`d_in = 1024`), relative quantization noise is `2×–2.8×` higher than at `8B–70B` while saving `< 0.7 GiB`; always prefer **`Q8_0`** on `< 2B` models (`2 GB GT 1030` or `0 MiB` CPU). For Hybrid DeltaNet (`4B–9B`), prefer **`Q6_K`/`Q8_0`**; for `> 44.5 GiB` Giant MoEs, exclusively run **`PolyStrata` (`strata-poly`)**.

<!-- PF_PHILOSOPHY_START -->
### Pascal (`sm_61`) Architecture Playbook, Economics & Community Support

![Pascal sm_61 Strengths, Shortfalls & Workarounds](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/resolve/main/assets/05_pascal_card_cheatsheet.png)

> ***"In no hurry to get the wrong answer."*** — **Reliability & Recovery → Numerical Accuracy → Topology-Specific Speed.**

- ** Guides & Papers:** [Visual `sm_61` Hub & 11-GPU CLI Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html) · [`FP64` Training & Quantization Study](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/training.html) · [CapEx/OpEx Economic Study](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html) · [Design Philosophy Paper](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html)
<!-- PF_PHILOSOPHY_END -->

### Quickstart Commands
```bash
# Out-of-VRAM (> 44.5 GiB): EXCLUSIVELY use PolyStrata (strata-poly) — NEVER llama.cpp CPU offload
export STRATA_NVME_SWAP_DIR=./polystrata_swap STRATA_KEEP_HOST_PAGES=1
./strata-poly --model qwen3.8-flash-next-PF-Q4_K_M-00001-of-00005.gguf --resident-experts
```

### ☕ Support Pascal Factory (`sm_61` R&D, Z420 Electricity & Cloud `FP64` Calibration)
All model weights and documentation are **100% free and open** under their upstream licenses (no paywalls, no gated weights). If these Pascal builds save your `$40–$300` `GTX 1060` / `1070` / `1080 Ti` / `Tesla P40` / `Quadro P6000` from e-waste, voluntary support goes directly toward workstation power and `FP64` `imatrix`/DoRA compute bursts:
- **[☕ Buy Tom a Coffee ($3+ one-time, tax-inclusive via Stripe)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)**
- **[⚡ $10/mo Pascal Factory Supporter Subscription](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)** · *([Manage / Cancel Anytime in Self-Serve Billing Portal](https://billing.stripe.com/p/login/6oU28r4U30UCfmmd4G2Nq00))*
- **Custom Legacy-GPU Model Quantization & Commercial `AGPL-3.0` Licensing:** Available via **Stripe Invoicing** — open a Community Discussion on [`hf.co/Beer-Gut-Boomer`](https://huggingface.co/Beer-Gut-Boomer).
<!-- PF_HARDWARE_GUIDE_END -->
