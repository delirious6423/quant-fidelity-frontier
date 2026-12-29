---
license: apache-2.0
library_name: gguf
quantized_by: Beer-Gut-Boomer
base_model: Qwen/Qwen3.8-27B
pipeline_tag: text-generation
tags:
  - gguf
  - pascal
  - sm61
  - dp4a
  - imatrix
  - q4_k
  - q6_k
  - q8_0
  - llama-cpp
  - sfnx
  - polystrata
  - pascal-requant
  - sm_61
  - pascal-factory
  - beer-gut-boomer
  - qdora
  - dora
  - fp64-imatrix
---

# Qwen3.8-27B-Pascal-GP102-GGUF

<!-- PF_BRAND_HEADER_START -->
![Pascal Factory Banner](./banner.png)

> **[⚡ Visual `sm_61` Hub & GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)** · **[🗂️ Tier Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-gp102-flagship-tier-1148-gb-6b28a1b89c724b64abd44f31)** · **[📦 Complete `sm_61` Suite](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[📊 `FP64` Pipeline](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/training.html)** · **[☕ Buy a Coffee ($3+)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)** · **[⚡ $10/mo Supporter](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)**

| Upstream Base | Pascal Tier | Official Reasoning / Context Budget | Required Driver & CUDA Stack |
| --- | --- | --- | --- |
| `Qwen/Qwen3.8-27B` | `GP102` Flagship (`11–48 GB`: `1080 Ti` / `P40` / `P6000`) | `32,768` think / `131,072` ctx (`enable_thinking` toggle) | Driver **`580 LTS`** (or `nvdriver` P2P) · **CUDA `12.6–12.9` (`< 13.0`)** · Standard GGUF v3 |
<!-- PF_BRAND_HEADER_END -->

<!-- PF_OPT_PROVENANCE_START -->
## Pascal Factory Optimization Provenance

**Highest Optimization Tier in This Repository:** **`Tier-3 · FP64 I-Matrix + QDoRA -> Pascal Requant`**

| Tier | Pipeline Performed |
| --- | --- |
| **`Tier-1`** | **Pascal Requant Only** — Pure `sm_61` linear format conversion (`Q4_K`/`Q4_1`/`Q6_K`/`Q8_0` + `F32` norms/routers/SSM; zero `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`/`F64`), no `FP64` I-Matrix, no LoRA/DoRA. |
| **`Tier-2`** | **`FP64` I-Matrix -> Pascal Requant** — `FP64`-accumulated `imatrix` calibration on high-precision weights followed by single-pass Pascal `sm_61` requantization (no LoRA/DoRA). |
| **`Tier-3`** | **`FP64` I-Matrix + Adapter Tuning (`DoRA` / `QDoRA` / `LoRA` / `QLoRA`) + `FP64` Merge -> Pascal Requant** — Exact verified adapter method merged in `FP64` + `FP64` `imatrix` -> single-pass Pascal `sm_61` requantization. |
| **`Tier-4`** | **Tuned-Teacher REAP + Post-REAP Recovery DoRA (`KL-DoRA`) + `FP64` I-Matrix -> Pascal Requant** — `FP64` REAP expert pruning after `FP64` I-Matrix + DoRA teacher tuning, followed by post-REAP `KL-DoRA` accuracy-recovery training (`FP64` merge) + `FP64` I-Matrix -> single-pass Pascal `sm_61` requantization. |

### Per-File Optimization Breakdown

| GGUF File / Shard Set | Size | Optimization Tier Performed | Exact Pipeline Details |
| --- | ---: | --- | --- |
| `qwen3.8-27b-PF-Q4_K_M.gguf` | 16.72 GiB | `Tier-3 · FP64 I-Matrix + QDoRA -> Pascal Requant` | FP64 I-Matrix + QDoRA [250 steps, CUDA FP64 merge] |
| `qwen3.8-27b-PF-Q8_0.gguf` | 27.05 GiB | `Tier-3 · FP64 I-Matrix + QDoRA -> Pascal Requant` | FP64 I-Matrix + QDoRA [250 steps, CUDA FP64 merge] |
| `qwen38_27b-pascal-Q4_K_M.gguf` | 14.94 GiB | `Tier-1 · Pascal Requant Only` | Direct requantization to pure Pascal sm_61 linear formats [no FP64 I-Matrix, no LoRA/DoRA] |
| `qwen38_27b-pascal-Q6_K.gguf` | 21.18 GiB | `Tier-1 · Pascal Requant Only` | Direct requantization to pure Pascal sm_61 linear formats [no FP64 I-Matrix, no LoRA/DoRA] |
<!-- PF_OPT_PROVENANCE_END -->

Audited **NVIDIA Pascal (`sm_61`, `GP108` -> `GP102`)** GGUF release of [**`Qwen/Qwen3.8-27B`**](https://huggingface.co/Qwen/Qwen3.8-27B), produced by [**Pascal Factory by Beer_Gut_Boomer**](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide).

- **Target Hardware Tier:** Tier 4 (`GP102` / `GP104` Dual or 24 GB Single)
- **Audit Gate:** [`pascal_gguf_audit.py`](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide) **PASS — `0` `BF16`, `0` `F16`, `0` `IQ*`, `0` `Q3_K`, `0` `Q5_K`, `0` `MXFP4`** + `SHA256SUMS`

---

### What Was Done to `Qwen3.8-27B-Pascal-GP102-GGUF` (Coding `imatrix` + Strict K-Quant Audit — Zero Weight Fine-Tuning)

1. **Zero Gradient Training (`do_lora = False`):** No LoRA or RL updates were applied to [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Keeping the upstream weights untouched avoids catastrophic forgetting or behavioral drift while converting native checkpoints (including `MXFP4` where present) cleanly for Pascal.
2. **Coding & Tool-Calling `llama-imatrix` Calibration:** Calibrated importance activations over our leakage-checked `~630K`-token `imatrix_pascal_coding.txt` corpus (`40%` Python/C++17/CUDA `sm_61`, `25%` `<tool_call>`/JSON, `20%` math/reasoning, `15%` prose) so `Q4_K`/`Q6_K` rounding preserves high-energy coding and tool-calling weights.
3. **Strict Pascal `sm_61` Linear K-Quantization & Audit:** Quantized exclusively to even-bitwidth linear K-quants (`Q4_K`, `Q6_K`, `Q8_0`) with `F32` norms/routers and verified **0 banned tensors** via [`pascal_gguf_audit.py`](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide) + `SHA256SUMS`.

---

## Why This Pipeline Exists for NVIDIA Pascal (`sm_61`) & Older `AVX1` Hosts

Standard community GGUFs are typically tuned for Ampere/Hopper Tensor Cores and modern `AVX2`/`AVX-512` CPUs, leaving critical performance and accuracy gaps on Pascal (`GT 1030`, `GTX 1050 Ti`, `Quadro P2000/P2200`, `GTX 1070/1080`, `Quadro P5000`, `GTX 1080 Ti`, `Tesla P40`, `Quadro P6000`) and Ivy Bridge (`AVX1+F16C`, zero `AVX2`/`FMA`/`BMI2`) workstations:

| Pipeline Layer | What It Changes | Why It Matters on Pascal `sm_61` |
| :--- | :--- | :--- |
| **1. Strict Linear K-Quant Profile & Audit** (`pascal_quantize.py` + `pascal_gguf_audit.py`) | Enforces **only** linear even-bitwidth `Q4_K`, `Q6_K`, `Q8_0` weights + `F32` norms/routers (`0` `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`/`MXFP4`) | Pascal `sm_61` has **zero Tensor Cores** and a **`1:64` native FP16 rate**, while supporting fast **INT8 `__dp4a`**. `block_q4_K` (`144 B`, `qs[128]`) aligns cleanly to **`128 B` GPU cache lines** and unpacks linear 4-bit nibbles in **2 ALU ops** before `__dp4a` (avoiding 9-op `IQ4_XS` lookup tables and extra `Q5_K` bitmask traffic). |
| **2. Coding & Tool-Calling `imatrix` Calibration** (`llama-imatrix`) | Passes `~630K` leakage-checked tokens (`40%` Python/C++17/CUDA `sm_61`, `25%` `<tool_call>`/JSON, `20%` math, `15%` prose) to compute Fisher/activation importance weights | Guides `Q4_K`/`Q6_K` rounding away from weights most sensitive to syntax, tool schemas, and structured outputs — recovering quantization accuracy with **zero base-model drift**. |
| **3. Targeted LoRA / Fake-`Q4_K` QAT-LoRA** | Runs coding/`<tool_call>` LoRA SFT on selected Worker Bees, and **Fake-`Q4_K` STE QAT-LoRA** on sparse MoE flagships (`Q4R 35B`, `Gemma-4-26B-A4B`, `Flint-v1.1`, `Ornith-1.5-35B`); intentionally skipped on base models where zero-drift conversion is preferred | Teaches attention and routing layers to compensate for `Q4_K` quantization noise and reinforces strict `<tool_call>` JSON formatting. |
| **4. Execution-Reward GRPO & `DFlash2`** (Sparse MoE Flagships) | Compiler-verified Python/C++17 rewards + `<tool_call>`/`</think>` RL, plus `DFlash2` draft distillation (`Q4R 35B`) | Improves executable single-shot/self-repair code generation and speculative draft acceptance on Pascal `sFNX`. |

> **Naming note:** `-Q4_K_M.gguf` (and `-Q6_K.gguf`) filenames use standard quant tags so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect every variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

---

## Matched Pascal `sm_61` Inference Engines

Full launch recipes across all 4 hardware quadrants: [**`ENGINE_MODEL_MATRIX.md`**](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/ENGINE_MODEL_MATRIX.md).

| Hardware Quadrant | Recommended Pascal (`sm_61`) Engine(s) | Notes |
| :--- | :--- | :--- |
| **Single-GPU In-VRAM** (`<= 23.0 GiB`) | Custom `ik_llama.cpp` (`sm_61`), Custom `llama.cpp`, [`Pascal-GP102-sFNX-Port`](https://github.com/Hypo30285/Pascal-GP102-sFNX-Port) | Fastest zero-offload path (`Quadro P6000 24 GB (`Q4_K`/`Q6_K`), Dual GTX 1080 Ti, Tesla P40`) |
| **Single-GPU Out-of-VRAM** (`4–16 GB` + Host RAM) | [**`PolyStrata`** (`strata-poly`)](https://github.com/Hypo30285/PolyStrata-on-13-year-old-Z420-with-RTX-1050Ti-4GB) | Required for any weights exceeding single-card VRAM (`PeerExpertCache` + Harmonic PLL) |
| **Multi-GPU In-VRAM** (`<= 44.5 GiB` Dual P6000/P40) | [`Q4R sFNX Race`](https://github.com/Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race), [`Qwen3.8-27B sFNX`](https://github.com/Hypo30285/Qwen-3.8-27B-Dense-sFNX-DFlash2-Inference-Engine), `ik_llama.cpp` | Dual-GPU TP=2 BAR1 P2P Ring & layer split with full KV headroom |
| **Multi-GPU Out-of-VRAM** (`> 44.5 GiB`) | **`PolyStrata`** Dual-GPU `PeerExpertCache` + `sm61-fnx-moe` | Required whenever model + `131K` KV exceeds `44.5 GiB` usable dual-card VRAM |

---

## Audited GGUF Files in This Repository

| File | Tensor Layout | Size | Recommended Pascal Fit |
| :--- | :--- | :---: | :--- |
| `qwen38_27b-pascal-Q4_K_M.gguf` | Q4_K weights + Q6_K embd/out + F32 norms/routers | `14.94 GiB` | Lowest VRAM fit — Quadro P6000 24 GB (`Q4_K`/`Q6_K`), Dual GTX 1080 Ti, Tesla P40 |
| `qwen38_27b-pascal-Q6_K.gguf` | Q6_K weights/embd + Q8_0 out + F32 norms/routers | `21.18 GiB` | Balanced near-BF16 precision for 8–24 GB Pascal GPUs |

> **Honest Verification Scope:** Every GGUF shard in this repository passed automated binary tensor inspection (`pascal_gguf_audit.py`) confirming strict linear K-quants + `F32` norms/routers (`banned=0`) and includes a matching entry in `SHA256SUMS`. On-hardware HP Z420 (`GP102` / `GP106` / `GP107` / `GP108`) prefill/decode tok/s and `coding_eval_v1` evaluations are conducted after cloud batch completion and logged in the upstream factory repository.

---

## Quickstart & Integrity Check

```bash
# 1. Verify download integrity
sha256sum -c SHA256SUMS

# 2. Run on Pascal-tuned llama.cpp / sFNX / PolyStrata (FlashAttention + KV reuse)
./llama-server -m qwen38_27b-pascal-Q4_K_M.gguf -ngl 999 -fa on -c 32768 --host 127.0.0.1 --port 8080
```

- **Training Scripts & Notebooks:** [https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)
- **Build Manifests & Calibration Corpus Metadata:** [`Beer-Gut-Boomer/pascal-training-checkpoints`](https://huggingface.co/Beer-Gut-Boomer/pascal-training-checkpoints) *(private staging archive for factory runs)*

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

<!-- PF_HARDWARE_GUIDE_START -->
## Pascal (`sm_61`) Hardware Fit, Quickstart CLI & Support

- **Primary Use Case:** Dense `27B` heavyweight coding (`20/20` `coding_eval_v1`) on `Dual GTX 1080 Ti` / `24 GB P40 / P6000`
- **Recommended Reasoning / Context Budget:** `32,768` think / `131,072` ctx (`enable_thinking` toggle)

### Per-File Suggested NVIDIA Pascal (`sm_61`) GPU (incl. KV Cache Headroom)
| GGUF Artifact | Size | Suggested Pascal GPU / Runtime |
| --- | ---: | --- |
| `qwen38_27b-pascal-Q4_K_M.gguf` | `14.94 GiB` | **Dual GTX 1080 Ti (2 × 11 GB = 22 GB)** / Single P40 / P6000 (24 GB) |
| `qwen38_27b-pascal-Q6_K.gguf` | `21.18 GiB` | Single Tesla P40 / Quadro P6000 (24 GB) |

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
# Single 24 GB (P40 / P6000) or Dual GTX 1080 Ti (2 x 11 GB = 22 GB VRAM)
ollama run hf.co/Beer-Gut-Boomer/Qwen3.8-27B-Pascal-GP102-GGUF
llama-cli -m qwen38_27b-pascal-Q4_K_M.gguf -ngl 99 -fa on
llama-cli -m qwen38_27b-pascal-Q4_K_M.gguf -ngl 99 -fa on -sm row -ts 1,1
```

### ☕ Support Pascal Factory (`sm_61` R&D, Z420 Electricity & Cloud `FP64` Calibration)
All model weights and documentation are **100% free and open** under their upstream licenses (no paywalls, no gated weights). If these Pascal builds save your `$40–$300` `GTX 1060` / `1070` / `1080 Ti` / `Tesla P40` / `Quadro P6000` from e-waste, voluntary support goes directly toward workstation power and `FP64` `imatrix`/DoRA compute bursts:
- **[☕ Buy Tom a Coffee ($3+ one-time, tax-inclusive via Stripe)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)**
- **[⚡ $10/mo Pascal Factory Supporter Subscription](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)** · *([Manage / Cancel Anytime in Self-Serve Billing Portal](https://billing.stripe.com/p/login/6oU28r4U30UCfmmd4G2Nq00))*
- **Custom Legacy-GPU Model Quantization & Commercial `AGPL-3.0` Licensing:** Available via **Stripe Invoicing** — open a Community Discussion on [`hf.co/Beer-Gut-Boomer`](https://huggingface.co/Beer-Gut-Boomer).
<!-- PF_HARDWARE_GUIDE_END -->

## 🔥 Newly Added `Colab `lora-fp64` Wave 2` Variants (Hot Off the Press)

> **🔥 HOT OFF THE PRESS — Community Testing Release (Pre-`N=200`):** Freshly verified clean by `pf-foundry` (`issues=0`, zero `IQ*`/`Q3_K`/`Q5_K`/`BF16`/`F16`, zero on-disk `F64`). **No full `N=200` benchmark suite has been run on these newly added weights yet** — we are releasing them early so Pascal `sm_61` community testers can run & share `GSM8K`, `ARC-C`, `MMLU-Pro`, and `HumanEval` results in parallel!

| File | Size | SHA-256 (prefix) | Audit |
| --- | ---: | --- | --- |
| `qwen3.8-27b-PF-Q4_K_M.gguf` | 16.72 GiB | `7d7d80192541a5ba...` | issues=0, arch=`qwen35`, n=770 |
| `qwen3.8-27b-PF-Q8_0.gguf` | 27.05 GiB | `3e27e5bb9722d082...` | issues=0, arch=`qwen35`, n=770 |

> **Naming note:** `-Q4_K_M.gguf` filenames use the standard `Q4_K_M` tag so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect the 4-bit variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q4_1` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

