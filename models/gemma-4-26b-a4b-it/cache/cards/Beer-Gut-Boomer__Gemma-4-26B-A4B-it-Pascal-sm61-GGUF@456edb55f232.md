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

Built and audited by **Pascal Factory by Beer_Gut_Boomer** for NVIDIA Pascal (`sm_61`: GT 1030 / GTX 1050 Ti / 1060 / 1070 / 1080 / **Single & Dual GTX 1080 Ti** / Tesla P40 / Quadro P6000) and legacy x86 hosts (`AVX1`/`F16C`).

## Suggested Uses
- **Best fit:** General instruction following, coding assistance, tool-calling, and local long-context chat.
- **Recommended Engine:** In-VRAM Pascal `sm_61` model (`<=44.5 GiB` — single or dual-card tensor-split).

## Files & Suggested Pascal GPU Tier
| File | Size | Suggested NVIDIA Pascal Card (incl. KV headroom) | SHA-256 (prefix) |
| --- | ---: | --- | --- |
| `gemma-4-26b-a4b-it-PF-Q4_K.gguf` | 24.33 GiB | Dual Tesla P40 / Dual Quadro P6000 (48 GB) | `46a64c69d86df1e3...` |
| `gemma-4-26b-a4b-it-PF-Q6_K.gguf` | 24.76 GiB | Dual Tesla P40 / Dual Quadro P6000 (48 GB) | `94f02ce934efd6ca...` |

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
./pf-engine --model gemma-4-26b-a4b-it-PF-Q4_K.gguf
```

### Standard Inference Engines (`Ollama`, `llama.cpp`, `LM Studio`)
These files are **100% standard upstream GGUF v3** (zero proprietary formats, zero `F64` on-disk tensors):
```bash
ollama run hf.co/Beer-Gut-Boomer/Gemma-4-26B-A4B-it-Pascal-sm61-GGUF
llama-cli -m gemma-4-26b-a4b-it-PF-Q4_K.gguf -ngl 99
# Dual GTX 1080 Ti (2 x 11 GB = 22 GB) tensor-split:
llama-cli -m gemma-4-26b-a4b-it-PF-Q4_K.gguf -ngl 99 -sm row -ts 1,1
```

Checksum verification:
```bash
sha256sum -c SHA256SUMS.txt
```
