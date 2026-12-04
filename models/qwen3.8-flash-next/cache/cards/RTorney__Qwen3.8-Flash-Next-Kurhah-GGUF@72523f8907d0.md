---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- gguf
- qwen3.8
- qwen4exp
- moe
- kurhah
- llama.cpp
---

# Qwen3.8-Flash-Next-Kurhah-GGUF

High-precision, **0%-pruned (ALL 512/512 experts)** GGUF quantizations of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (176.94B total / ~3B active) quantized directly from the official BF16 checkpoint for **24 GB (1× RTX 3090/4090)** and **48 GB (2× RTX 3090 / 1× 48 GB)** GPUs.

![Qwen3.8-Flash-Next-Kurhah-GGUF Benchmarks](assets/benchmarks.svg)

## Available Files

| File | Total Size | GPU VRAM (Resident) | Flash/RAM PLE (`TENSOR_READ_LAZY`) | Experts | Blind 100ch KLD | Top-1 | Top-5 | Blind PPL | Target Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.8-Flash-Next-Kurhah-48G-V2-PV.gguf`** ⭐ | 70.47 GiB | **43.64 GiB** | 26.82 GiB (`Q4_0`) | **512/512 (0% pruned)** | **0.2658** | **82.79%** | **97.76%** | **4.5166** | 48 GB VRAM (2× RTX 3090 / A6000 / L40S) |
| **`Qwen3.8-Flash-Next-Kurhah-24G-IQ1S-PV.gguf`** ⚡ | 48.57 GiB | **21.74 GiB** | 26.82 GiB (`Q4_0`) | **512/512 (0% pruned)** | — | — | — | — | **Single 24 GB GPU (1× RTX 3090/4090)** |
| `Qwen3.8-Flash-Next-Kurhah-48G-IQ3-PV.gguf` | 70.5 GiB | 43.6 GiB | 26.82 GiB (`Q4_0`) | 512/512 (0% pruned) | 0.3438 | — | — | — | Legacy v1 (superseded by `48G-V2-PV`) |

> **Teacher reference:** Official `Qwen/Qwen3.8-Flash-Next` BF16 Blind 100-chunk (51,200 tokens) `PPL = 4.6756`.  
> `48G-V2-PV` achieves **`-22.2%` lower KLD** than `UD-IQ1_S` (`0.2658` vs `0.3418`) and matches `UD-IQ2_XS` perplexity (`4.5166` vs `4.5148`) in smaller resident GPU VRAM (`43.64 GiB` vs `43.80 GiB`).

## Live `1× RTX 3090` SOLO Benchmark (`24G-IQ1S-PV`, 280 W PL)

Measured with `llama-bench` (`-ngl 999 -fa 1`) on a single **NVIDIA GeForce RTX 3090 24 GB** (power-limited to 280 W), **100% resident in VRAM (0% MoE offload)**:

| Context Depth | KV Cache | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) |
|---:|---|---:|---:|---:|
| `d=0` | `F16` | 1,784.8 | **2,129.8** | **94.11** |
| `d=4,096` | `F16` | 1,879.7 | 1,981.2 | **90.67** |
| `d=8,192` | `F16` | 1,776.9 | 1,866.7 | **90.04** |
| `d=16,384` | `F16` | 1,436.2 | 1,660.8 | **88.47** |
| `d=32,768` | `Q8_0` | 1,746.3 | 1,805.4 | **66.44** |

## Quickstart (`llama.cpp`)

Requires a recent `llama.cpp` build with `qwen4exp` architecture support.

```bash
# Single 24 GB GPU (RTX 3090 / 4090) — 32K context
llama-server \
  -m Qwen3.8-Flash-Next-Kurhah-24G-IQ1S-PV.gguf \
  -ngl 999 -fa 1 -c 32768 -ctk q8_0 -ctv q8_0 \
  --port 8080

# Dual 24 GB / Single 48 GB GPU — Flagship 48G-V2-PV
llama-server \
  -m Qwen3.8-Flash-Next-Kurhah-48G-V2-PV.gguf \
  -ngl 999 -fa 1 -c 65536 -ctk q8_0 -ctv q8_0 \
  --port 8080
```

*Built by [Ruben Torney (RTorney)](https://huggingface.co/RTorney) — Kurhah Local AI R&D.*
