---
license: mit
base_model: zai-org/GLM-5.3-Flash
tags:
  - gguf
  - quantized
  - kurhah
  - pv-tuning
  - gkd
  - reap
  - glm5
  - vision
  - moe
---

# GLM-5.3-Flash-Kurhah-GGUF

High-efficiency GGUF quantizations of **[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (`305.8 GiB` native FP8, 45 layers, Hybrid KDA + MLA + mHC + 288 MoE experts + Vision), quantized **directly from the official FP8 base weights** (never requantized from third-party GGUFs) using:
- **Exact Per-Expert `imatrix[e]` Calibration** across a 1,536-chunk multilingual / code / math corpus (`786,432` tokens),
- **Step-1 PV-Tuning** (refining exact FP16 super-block `d`-scales directly inside every MoE expert tensor with **0 extra bytes**),
- **True-FP8 Teacher Generalized Knowledge Distillation (GKD)** on routers, shared experts, KDA gates, mHC & norms (`0.96` epochs, zero overfit),
- **REAP Activation-Saliency Expert Pruning** for the `2× RTX 3090 (48 GiB)` Ultra tier (`128E`, fits 100% in VRAM + Vision `mmproj`).

![Pareto Frontier](pareto-glm53-kurhah.svg)

## Verified Benchmarks (100% Honest, True Official FP8 Teacher)

All blind KLD / Top-1 / Top-5 / PPL numbers are measured against the **exact official `zai-org/GLM-5.3-Flash` FP8 teacher** on 100 unseen `wikitext-2` chunks (`51,200` tokens, Teacher PPL = `4.2829`). C++ PPL and throughput are verified end-to-end in `llama.cpp`.

| Model File | Size | Experts | Blind 100ch KLD ↓ | Blind Top-1 ↑ | Blind Top-5 ↑ | Blind PPL ↓ | C++ OOD Code PPL (`llama-context.cpp`) ↓ | C++ Wikitext-2 5ch PPL ↓ | Blackwell RTX PRO 6000 Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`GLM-5.3-Flash-Kurhah-XS-288E-PV.gguf`** | **86.62 GiB** | **288 / 288 (0% pruned)** | **0.4378** *(was 0.6089)* | **75.14%** | **94.92%** | **5.2271** *(Δ+0.94)* | **2.4384** *(was 2.7712)* | **2.4742** *(was 3.0968)* | **73.4 t/s** gen · **238.6 t/s** pp |
| **`GLM-5.3-Flash-Kurhah-Ultra-128E-3090-PV.gguf`** | **43.45 GiB** | **128 / 288 (REAP-55%)** | **0.8556** *(was 1.3522)* | **65.63%** | **89.07%** | **8.1990** *(was 15.09)* | **3.4302** | **5.7039** | **74.0 t/s** gen · **247.5 t/s** pp |
| **`mmproj-GLM-5.3-Flash-bf16.gguf`** | **1.10 GiB** | Official BF16 Vision | — | — | — | — | — | — | Multimodal projector |

## Which File Should I Choose?

- **`GLM-5.3-Flash-Kurhah-XS-288E-PV.gguf` (`86.62 GiB`)**: **Best overall quality** — keeps **all 288 experts intact**, achieves `ΔPPL = +0.94` vs the `305.8 GiB` official FP8 model (`3.53×` compression) and `2.4384` OOD C++ code PPL. Fits 100% in VRAM on a 96 GB GPU (RTX PRO 6000 / H100+ / Mac Studio 128 GB+) or fast hybrid VRAM+RAM.
- **`GLM-5.3-Flash-Kurhah-Ultra-128E-3090-PV.gguf` (`43.45 GiB`)**: **Designed for `2× RTX 3090` / `2× RTX 4090` (`48 GiB` VRAM)** — fits **100% in VRAM alongside the `1.10 GiB` BF16 Vision projector + KV cache** with Step-1 PV-Tuning (`44.0M` `d`-scales) + True-FP8 GKD (`-36.7%` blind KLD, `-45.6%` blind PPL vs un-distilled REAP-128E).

## Quick Usage (`llama.cpp`)

```bash
llama-cli -m GLM-5.3-Flash-Kurhah-XS-288E-PV.gguf \
  --mmproj mmproj-GLM-5.3-Flash-bf16.gguf \
  -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0
```


### Live `2× RTX 3090` (48 GB VRAM) Verification — `Ultra-128E-3090-PV` + Vision `mmproj`

Measured live on `2× NVIDIA RTX 3090 24 GB` (280 W power limit, Flash Attention ON, `8K Q8_0` KV cache, **100% VRAM**, zero CPU offload, with `mmproj-GLM-5.3-Flash-bf16.gguf` loaded simultaneously):

| Metric | Measured Value |
|---|---|
| **VRAM Used (`GPU 0` / `GPU 1`)** | `23,769 MiB` (`336 MiB` free) / `23,999 MiB` (`128 MiB` free) — **100% VRAM + Vision!** |
| **Generation Speed (10-prompt suite)** | **`33.3 tok/s`** mean (`33.4 tok/s` peak) |
| **Prompt Processing (`pp`)** | **`82.4 tok/s`** mean (`120.6 tok/s` peak) |
| **Load Time** | `20 s` |
| **Thermals & Power** | `48–51 °C` at `110–120 W` per card |
