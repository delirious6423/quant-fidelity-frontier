---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - gguf
  - pascal
  - sm_61
  - dp4a
  - imatrix
  - qlora
  - pascal-factory
  - beer-gut-boomer
---

# Qwen3.8-Flash-Next-Pascal-sm61-GGUF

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
   - Raw `E2M1` 4-bit float (`NVFP4`/`MXFP4`) only has **15 distinct non-zero values** (`±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`).
   - Stock `IQ4_NL` degrades KL divergence **`3.2×` worse than `Q8_0`** on `Inkling-2-Mini` (`0.0095` vs `0.0030` in `ggml-org`'s own benchmark) while costing **9 ALU ops per `int32` LUT lookup** on Pascal `sm_61`.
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

<!-- PF_PHILOSOPHY_START -->
## Pascal (`sm_61`) Architecture Playbook, Philosophy & Economics

![Pascal sm_61 Strengths, Shortfalls & Workarounds](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/resolve/main/assets/05_pascal_card_cheatsheet.png)

> ***"In no hurry to get the wrong answer."*** — **Reliability & Recovery → Numerical Accuracy → Topology-Specific Speed.**

1. **Play Up Strengths:** Native `INT8 __dp4a` (`~48 TOPS`), `128 B` cache-aligned linear K-quants (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_1`), `432–484 GB/s` GDDR5X, direct `BAR1_P2P`, and `FP64` accuracy accumulators — **100% standard `Ollama`, `llama.cpp`, and `LM Studio` GGUF v3**.
2. **Bypass Shortfalls:** `0` Tensor Cores / `1:64` `FP16` / `0` `BF16` → `F32` norms + `__dp4a`; `0` `IQ*` LUTs (`9` ALU ops) or odd `Q3_K`/`Q5_K`; open-source [`nvdriver`](https://github.com/nvdriver/nvdriver) unlocks multi-GPU GTX `BAR1_P2P` (`+15.9%`); `PolyStrata` runs `>44.5 GiB` MoEs via host RAM.
3. **Asymmetric Cloud-Burst Economics & Strict Privacy (`DL-020` / `DL-021`):** Occasional `~$0.50–$2.20` Spot bursts on public weights beat `$3,000–$15,000+` idle home servers while **`0` user prompts, `0` private data, and `0` HF write tokens** ever touch cloud containers. All private inference runs **100% offline** on `$40–$300` local Pascal GPUs.

**Visual Guides & Papers (Un-Gated Public Hub):**
- **[Visual `sm_61` Architecture Hub & Interactive GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)**
- **[The Economics of Pascal Factory](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html)** · [Raw Markdown](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/ECONOMICS_OF_PASCAL_FACTORY.md)
- **[Design Philosophy & Help Reference](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html)** · [Raw Markdown](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/PASCAL_FACTORY_DESIGN_PHILOSOPHY_AND_HELP_REFERENCE.md)
- **[Complete Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[Live Cloud Monitor](https://hypo30285.github.io/pascal-factory-monitor/)**
<!-- PF_PHILOSOPHY_END -->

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
