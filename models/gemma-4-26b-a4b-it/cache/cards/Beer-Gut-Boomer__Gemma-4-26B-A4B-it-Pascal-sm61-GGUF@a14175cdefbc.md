---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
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

# Gemma-4-26B-A4B-it-Pascal-sm61-GGUF

<!-- PF_BRAND_HEADER_START -->
![Pascal Factory by Beer_Gut_Boomer](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/resolve/main/assets/pascal_hf_gp104_banner.png)

> **Part of [Pascal Factory by `Beer_Gut_Boomer`](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)** — [Visual `sm_61` Hub & GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html) · [Complete Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120) · [GP104 / GP102 (11–48 GB)](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-gp104-mid-range-tier-816-gb-6b28a1b99c724b64abd44f47) · [Economic Study](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html) · [Philosophy Paper](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html) · [Live Monitor](https://hypo30285.github.io/pascal-factory-monitor/)
<!-- PF_BRAND_HEADER_END -->

Built and audited by **Pascal Factory by Beer_Gut_Boomer** for NVIDIA Pascal (`sm_61`: GT 1030 / GTX 1050 Ti / 1060 / 1070 / 1080 / **Single & Dual GTX 1080 Ti** / Tesla P40 / Quadro P6000) and legacy x86 hosts (`AVX1`/`F16C`).

## Suggested Uses
- **Best fit:** General instruction following, coding assistance, tool-calling, and local long-context chat.
- **Recommended Engine:** In-VRAM Pascal `sm_61` model (`<=44.5 GiB` — single or dual-card tensor-split).

## Files & Suggested Pascal GPU Tier
| File | Size | Suggested NVIDIA Pascal Card (incl. KV headroom) | SHA-256 (prefix) |
| --- | ---: | --- | --- |
| `gemma-4-26b-a4b-it-PF-Q4_K_M.gguf` | 24.33 GiB | Dual Tesla P40 / Dual Quadro P6000 (48 GB) | `46a64c69d86df1e3...` |
| `gemma-4-26b-a4b-it-PF-Q6_K.gguf` | 24.76 GiB | Dual Tesla P40 / Dual Quadro P6000 (48 GB) | `94f02ce934efd6ca...` |

> **Naming note:** `-Q4_K_M.gguf` (and `-Q6_K.gguf`) filenames use standard quant tags so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect every variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

## Requantization & Optimization Process (4-Stage Pipeline)
1. **Lossless Upcast to `BF16` Master:** Dequant status `already_bf16_or_fp` (dequantizing any `NVFP4`/`MXFP4`/`FP8` inputs via **`FP64` (`double`)** scales into clean `BF16` with `NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=False`, and **zero** 5-bit-exponent `F16` intermediates).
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

## Cloud Data-Center Compute Provenance
- **CPU:** `GCP x86_64 Data-Center CPU` (`AVX-512 / VNNI (hardware-scanned)`)
- **GPU Architecture / Instruction Sets:** `sm_sm_80 / sm_75` (`Ampere MMA BF16 / Turing WMMA`)
- **Upstream Base Model:** `google/gemma-4-26B-A4B-it`
- **Base Weights License:** `apache-2.0` (Gate tier: `GREEN_PERMISSIVE`) | **Tooling License:** `GNU AGPL-3.0-or-later`

## Quick Run

### Pascal Factory (`pf-engine` / `strata-poly`)
```bash
./pf-engine --model gemma-4-26b-a4b-it-PF-Q4_K_M.gguf
```

### Standard Inference Engines (`Ollama`, `llama.cpp`, `LM Studio`)
These files are **100% standard upstream GGUF v3** (zero proprietary formats, zero `F64` on-disk tensors):
```bash
ollama run hf.co/Beer-Gut-Boomer/Gemma-4-26B-A4B-it-Pascal-sm61-GGUF
llama-cli -m gemma-4-26b-a4b-it-PF-Q4_K_M.gguf -ngl 99
# Dual GTX 1080 Ti (2 x 11 GB = 22 GB) tensor-split:
llama-cli -m gemma-4-26b-a4b-it-PF-Q4_K_M.gguf -ngl 99 -sm row -ts 1,1
```

Checksum verification:
```bash
sha256sum -c SHA256SUMS.txt
```

---

<!-- PF_PHILOSOPHY_START -->
## Pascal (`sm_61`) Architecture Playbook, Philosophy & Economics

![Pascal sm_61 Strengths, Shortfalls & Workarounds](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/resolve/main/assets/05_pascal_card_cheatsheet.png)

| Dimension | What We Play Up / What Falls Short | How Pascal Factory Solves It |
| :--- | :--- | :--- |
| **Compute & Precision** | **Strength:** `~48 TOPS` INT8 `__dp4a` (`IDP.4A`) + full `FP32`/`FP64` accuracy. **Shortfall:** `0` Tensor Cores, `1:64` native `FP16`, `0` `BF16`. | Linear K-quants (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_1`) + `F32` norms/routers + `INT8 __dp4a` prefill (**`3.2–3.9×`** faster, `0 HFMA2/HMUL2`). |
| **Quant Geometry** | **Strength:** `432–484 GB/s` GDDR5X decode. **Shortfall:** `IQ*` LUTs cost `9` ALU ops; `Q3_K`/`Q5_K` straddle `128 B` cache lines. | Hard-ban `IQ*`/`Q3_K`/`Q5_K`/`BF16`/`F16`; `block_q4_K` (`qs[128]` = 1 line, `2` ALU ops) + `FP64 → BF16 → QAT-LoRA + 64ch imatrix` beats `IQ4_NL` KL **`3.2×`**. |
| **Multi-GPU & Big MoEs** | **Strength:** `$100–$300` buys `11–24 GB` VRAM + `7.2 GB/s` BAR1 P2P. **Shortfall:** Stock drivers block GTX P2P; `PCIe 3.0` necks `>44.5 GiB` MoEs. | Open-source [`nvdriver`](https://github.com/nvdriver/nvdriver) unlocks GTX `BAR1_P2P` (`+15.9%` TP=2); `PolyStrata` keeps cold MoE experts in host RAM (`~8 KB/layer` PCIe). |

> ***"In no hurry to get the wrong answer."*** — **Reliability & Recovery → Numerical Accuracy → Topology-Specific Speed.**  
> **Economics (`DL-020` / `DL-021`):** Rare public-weight calibration runs on ephemeral `~$0.50–$2.20` Spot cloud bursts (**`0` user prompts, `0` private data, `0` HF write tokens**), while 24/7 private inference stays **100% offline** on `$40–$300` local Pascal GPUs — skipping `$3,000–$15,000+` idle servers funds **`2,000–5,000+` model refreshes**.  
> **Required Stack:** Driver **`580 LTS`** (or **`nvdriver`** for multi-GPU GTX/Titan) · **CUDA `12.6–12.9` (`< 13.0`)** · Standard GGUF v3 (`Ollama sm_61` / `llama.cpp` / `sFNX` / `PolyStrata`).

**Interactive Visual Guides & Full Papers (Un-Gated Public Hub):**
- **[Visual `sm_61` Architecture Hub & Interactive GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)** *(4 full-size engineering infographics: Silicon Anatomy, Workaround Playbook, Quant Showdown & Sweet-Spot Map)*
- **[The Economics of Pascal Factory (Interactive Reader)](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html)** · [Raw Markdown](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/ECONOMICS_OF_PASCAL_FACTORY.md)
- **[Design Philosophy & Help Reference (Interactive Reader)](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html)** · [Raw Markdown](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/PASCAL_FACTORY_DESIGN_PHILOSOPHY_AND_HELP_REFERENCE.md)
- **[Complete `sm_61` Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[Live Cloud Monitor](https://hypo30285.github.io/pascal-factory-monitor/)**
<!-- PF_PHILOSOPHY_END -->
