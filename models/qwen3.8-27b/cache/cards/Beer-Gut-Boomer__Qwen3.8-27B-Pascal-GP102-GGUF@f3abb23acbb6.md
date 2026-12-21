---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
pipeline_tag: text-generation
library_name: gguf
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
---

# Qwen3.8-27B-Pascal-GP102-GGUF

<!-- PF_BRAND_HEADER_START -->
![Pascal Factory by Beer_Gut_Boomer](banner.png)

> **Part of [Pascal Factory by `Beer_Gut_Boomer`](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)** — [`sm_61` Hub Space](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide) · [Complete Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120) · [GP102 Flagship (11–48 GB)](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-gp102-flagship-tier-1148-gb-6b28a1b89c724b64abd44f31) · [Economic Study](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html) · [Philosophy Paper](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html) · [Live Cloud Monitor](https://hypo30285.github.io/pascal-factory-monitor/)
<!-- PF_BRAND_HEADER_END -->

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
| `qwen38_27b-pascal_q4k.gguf` | Q4_K weights + Q6_K embd/out + F32 norms/routers | `14.94 GiB` | Lowest VRAM fit — Quadro P6000 24 GB (`Q4_K`/`Q6_K`), Dual GTX 1080 Ti, Tesla P40 |
| `qwen38_27b-pascal_q6k.gguf` | Q6_K weights/embd + Q8_0 out + F32 norms/routers | `21.18 GiB` | Balanced near-BF16 precision for 8–24 GB Pascal GPUs |

> **Honest Verification Scope:** Every GGUF shard in this repository passed automated binary tensor inspection (`pascal_gguf_audit.py`) confirming strict linear K-quants + `F32` norms/routers (`banned=0`) and includes a matching entry in `SHA256SUMS`. On-hardware HP Z420 (`GP102` / `GP106` / `GP107` / `GP108`) prefill/decode tok/s and `coding_eval_v1` evaluations are conducted after cloud batch completion and logged in the upstream factory repository.

---

## Quickstart & Integrity Check

```bash
# 1. Verify download integrity
sha256sum -c SHA256SUMS

# 2. Run on Pascal-tuned llama.cpp / sFNX / PolyStrata (FlashAttention + KV reuse)
./llama-server -m qwen38_27b-pascal_q4k.gguf -ngl 999 -fa on -c 32768 --host 127.0.0.1 --port 8080
```

- **Training Scripts & Notebooks:** [https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)
- **Build Manifests & Calibration Corpus Metadata:** [`Beer-Gut-Boomer/pascal-training-checkpoints`](https://huggingface.co/Beer-Gut-Boomer/pascal-training-checkpoints) *(private staging archive for factory runs)*

<!-- PF_PHILOSOPHY_START -->
## Pascal Factory Philosophy & Economics

> ***"In no hurry to get the wrong answer."*** — **Reliability & Recovery → Numerical Accuracy → Topology-Specific Speed.**

1. **Engine Dictates Quantization (Zero Silent Degradation):** Pascal (`sm_61`, zero Tensor Cores, native INT8 `__dp4a`) and legacy workstation CPUs (`Ivy Bridge AVX1+F16C`) punish non-linear LUT and split-plane quants. Every release uses **`FP64` upcast/merge/reductions**, highest-precision **`BF16`/`F32`-only `llama-imatrix`** calibration, and single-pass linear **`Q4_K` / `Q6_K` / `Q8_0` / `Q4_1` + `F32` norms/routers** (`0` `IQ*`, `0` `Q3_K`/`Q5_K`, `0` `BF16`/`F16` 2D trunks) — **100% standard `Ollama`, `llama.cpp`, and `LM Studio` GGUF v3**.
2. **Progressive Pascal HomeLab (`2 GB → 48 GB+`):** A budget starter PC (`$40–$120` `GT 1030 2 GB` / `GTX 1050 Ti 4 GB` / `GTX 1060 6 GB`) is a first-class citizen, scaling smoothly to `Dual GTX 1080 Ti (22 GB)`, `Tesla P40 (24 GB)`, `Dual Quadro P6000 (48 GB)`, and out-of-VRAM `PolyStrata` host RAM for `80B–235B+` models.
3. **Asymmetric Cloud-Burst Economics & Strict Privacy Boundary (`DL-020` / `DL-021`):** Calibrating and quantizing a `20B–177B` model is a rare bursty job (`~$0.50–$2.20` on ephemeral Spot cloud compute with `0s` cached toolchains), whereas private inference runs daily. Skipping a single `$3,000–$15,000+` idle home AI server funds **`2,000–5,000+` model refreshes** — while **`0` user prompts, `0` private data, and `0` Hugging Face write tokens** ever touch cloud containers. All private inference stays **100% offline** on local Pascal GPUs.

**Read the Full Papers (Public on Hugging Face):**
- **[The Economics of Pascal Factory (Study)](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/ECONOMICS_OF_PASCAL_FACTORY.md)** · [Interactive Reader](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/economics.html)
- **[Pascal Factory Design Philosophy & Help Reference (Paper)](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/blob/main/docs/PASCAL_FACTORY_DESIGN_PHILOSOPHY_AND_HELP_REFERENCE.md)** · [Interactive Reader](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/philosophy.html)
- **[Pascal Factory `sm_61` Hub Space](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)** · **[Complete Collection](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[Live Cloud Monitor](https://hypo30285.github.io/pascal-factory-monitor/)**
<!-- PF_PHILOSOPHY_END -->

<!-- PF_HARDWARE_GUIDE_START -->
## Pascal Factory Hardware Guide, Suggested Uses & Requantization Pipeline

- **Suggested Uses:** High-capability coding & reasoning on **Dual GTX 1080 Ti (22 GB)** / P40 / P6000
- **Current Optimization Status:** ~630K Coding `imatrix` + linear Pascal K-quants (`do_lora=False` — queued for Wave 4 full QAT-LoRA refresh)
- **Flagship Engine & Foundry:** [Pascal Factory by Beer_Gut_Boomer](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)
- **Collection (`<= 50B` Single Pascal & Dual GTX 1080 Ti):** [Pascal Factory — Complete sm_61 Suite](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-sm-61-tuned-llm-and-engine-suite-6b201cb3437f5c528d392120)

### Recommended NVIDIA Pascal (`sm_61`) GPU per File
| GGUF File | Size | Suggested Pascal GPU (incl. KV Cache Headroom) |
| --- | ---: | --- |
| `qwen38_27b-pascal_q4k.gguf` | 14.94 GiB | **Dual GTX 1080 Ti (2 × 11 GB = 22 GB)** / Single P40 / P6000 (24 GB) |
| `qwen38_27b-pascal_q6k.gguf` | 21.18 GiB | Single Tesla P40 / Quadro P6000 (24 GB) |

### Pascal Factory 4-Stage Pipeline & Cloud GPU Process
1. **Lossless Upcast to `BF16` Master:** Any `NVFP4`/`MXFP4`/`FP8` weights are dequantized in **`FP64` (`double`)** into clean `BF16` (`NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=False`, **zero** `F16` intermediates).
2. **Fake-`Q4_K` STE QAT-LoRA Adaptation & `FP64` Merge:** Fine-tuned on data-center cloud GPUs (**Vertex AI `A100 40/80 GB` `sm_80` Ampere `MMA` BF16 / `T4` `sm_75` Turing Tensor Cores + `AVX-512` / `AVX-512_VNNI` CPUs**) using group-32 Straight-Through Estimator `Q4_K` noise hooks, merged back shard-by-shard in **`FP64`**.
3. **Highest-Precision `BF16` `llama-imatrix` Calibration:** Importance weights computed strictly on unquantized `BF16`/`F32` weights over the 3-domain C++/CUDA + Python + general corpus.
4. **Single-Pass Linear `sm_61` `__dp4a` Requantization:** Even-bitwidth linear quants (`Q4_K`, `Q6_K`, `Q8_0`; `Q4_1`/`Q8_0` fallback for `ne[0] % 256 != 0 && ne[0] % 32 == 0`), `F32` norms/routers/SSM/PLE, **zero** `IQ*`/`Q3_K`/`Q5_K`, **zero** on-disk `F64` — **100% standard `Ollama` / `llama.cpp` / `LM Studio` GGUF v3**.

### Why Fidelity Matches — and Can Beat — Upstream Compressed / Stock Quants
1. **Upstream `FP4` (`NVFP4` / `MXFP4`) & Stock `IQ4_NL` Trade Off Precision or Pascal Speed:**
   - Raw `E2M1` 4-bit float (`NVFP4`/`MXFP4`) only has **15 distinct non-zero values** (`±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`).
   - Stock `IQ4_NL` degrades KL divergence **`3.2×` worse than `Q8_0`** on `Inkling-2-Mini` (`0.0095` vs `0.0030` in `ggml-org`'s own benchmark) while costing **9 ALU ops per `int32` LUT lookup** on Pascal `sm_61`.
2. **How Pascal Factory Recovers & Protects Accuracy:**
   - **`FP64` Unpack → `BF16` Master:** Eliminates `F16` exponent clipping and `FP32` intermediate double-rounding.
   - **`Fake-Q4_K` STE `QAT-LoRA` + `FP64` Merge:** Injects group-32 quantization step noise during 40–64 SFT steps on coding/reasoning data so attention, down-projection, and router weights actively adjust *around* quantization boundaries before the final quant pass — recovering rounding error from upstream `FP4`/`FP8` checkpoints.
   - **64-Chunk `BF16` `v6` `FP64` GPU `llama-imatrix`:** Allocates bit precision per channel by true `FP64` squared activation importance (`∑ x²`) instead of blind uniform min/max scaling.
   - **Selective `F32` / `Q8_0` Armor + Linear `__dp4a` `Q4_K`/`Q6_K`/`Q4_1`:** Routers, norms, SSM/Mamba-2 states, loop controllers, and sensitive `ffn_down` matrices stay in `F32` or `Q8_0` (`KL ≈ 0.0030`), while bulk expert weights use 2-op linear nibbles into Pascal hardware `IDP4A` (`INT8×4`) — running at `60–130+ tok/s` on `$120–$300` Pascal GPUs (`GTX 1080 Ti`, `P40`, `P6000`) and standard `Ollama` / `llama.cpp`.

```bash
# Single GPU (Ollama or llama.cpp)
ollama run hf.co/Beer-Gut-Boomer/Qwen3.8-27B-Pascal-GP102-GGUF
llama-cli -m qwen38_27b-pascal_q4k.gguf -ngl 99

# Dual GTX 1080 Ti (2 x 11 GB = 22 GB VRAM) tensor-split
llama-cli -m qwen38_27b-pascal_q4k.gguf -ngl 99 -sm row -ts 1,1
```
<!-- PF_HARDWARE_GUIDE_END -->
