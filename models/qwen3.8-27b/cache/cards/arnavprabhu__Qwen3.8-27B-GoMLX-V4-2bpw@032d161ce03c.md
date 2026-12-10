---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
- en
- zh
- multilingual
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: mlx
tags:
- GoMLX
- gomlx
- gomlx-sym-block-int
- mlx
- mlx-vlm
- apple-silicon
- apple-m5
- apple-m6
- nax
- metal
- metal-4
- omlx
- quantization
- symmetric-quantization
- block-integer
- hadamard
- fwht
- gptaq
- yaqa
- conversational
- custom_code
- qwen3.8
- qwen3.8-27b
- dense
- v4-2bpw
- w2v8
- w25v4
- w3v4
- vector-quantization
- 2-bit
---

<div align="center">

<img src="https://raw.githubusercontent.com/arnavprabhu/GoMLX/main/docs/images/gomlx-logo.png" alt="GoMLX" width="96">

# Qwen3.8-27B-GoMLX-V4-2bpw

<p><b>Apple Silicon Metal 4 NAX quantization of <code>Qwen/Qwen3.8-27B</code> — powered by <a href="https://github.com/arnavprabhu/GoMLX">GoMLX</a>.</b></p>

<p>
  <a href="https://github.com/arnavprabhu/GoMLX"><img src="https://img.shields.io/badge/Engine-GoMLX%20V4-059669?style=for-the-badge&logo=github" alt="GoMLX V4"></a>
  <img src="https://img.shields.io/badge/Size-10.08%20GB-10b981?style=for-the-badge" alt="Size">
  <img src="https://img.shields.io/badge/Prefill-535%20tok%2Fs%20(1.41%C3%97%20vs%20GGUF)-0ea5e9?style=for-the-badge" alt="Prefill">
  <img src="https://img.shields.io/badge/5.0%C3%97%20Lower%20KLD-vs%20oQ2-8b5cf6?style=for-the-badge" alt="Metric">
</p>

<p>
  <a href="https://huggingface.co/Qwen/Qwen3.8-27B"><img src="https://img.shields.io/badge/Base%20Model-Qwen%2FQwen3.8--27B-6366f1" alt="Base Model"></a>
  <a href="https://github.com/jundot/omlx"><img src="https://img.shields.io/badge/Upstream-jundot%2Fomlx-64748b" alt="Upstream oMLX"></a>
  <img src="https://img.shields.io/badge/Recommended%20RAM-16–24%20GB+%20Mac-111827?logo=apple" alt="RAM">
  <img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="Apache 2.0">
</p>

</div>

---

## Overview

Ultra-compact **2-bpw GoMLX V4** quantization of `Qwen/Qwen3.8-27B` (64-layer dense VLM). Uses 8D and 4D half-normal Block Vector Quantization (`W2V8` / `W25V4` / `W3V4`) with `FWHT-128`, 4-stage GPTAQ, and YAQA Fisher allocation — achieving **5.0× lower KL divergence than `oQ2` (`0.1638` vs `0.8187`)** while being **1.24 GB smaller** and running **1.41× faster prefill** than Unsloth `UD-Q2_K_XL` (`535` vs `379 tok/s`).

- **Format:** `W2V8` / `W25V4` / `W3V4` (VLM) (`GS=128`, fused in-register `FWHT-128`, zero zero-point/bias overhead)
- **Disk Size:** `10.08 GB`
- **Recommended Hardware:** Apple Silicon M1–M6 (tuned for **M5 / M6 Metal 4 NAX**), **16–24 GB+ Mac**

---

## Pareto Frontier vs. oMLX (`oQe`/`oQh`) & Unsloth GGUF

Measured on a **64 GB Apple M5 Pro (20-core GPU, Metal 4 NAX)** against the exact BF16 teacher on 2,040 strictly held-out tokens.

<p align="center">
  <img src="assets/pareto_qwen38_27b_size.png" alt="Qwen/Qwen3.8-27B Quality vs Size Pareto Frontier" width="100%">
</p>

<p align="center">
  <img src="assets/pareto_qwen38_27b_speed.png" alt="Qwen/Qwen3.8-27B Quality vs Prompt Speed Pareto Frontier" width="100%">
</p>

### Full Benchmark Comparison

| Tier | Model | Size ↓ | Clean KL ↓ | P99 KL ↓ | Top-1% ↑ | Prefill ↑ | Decode ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| 2-bpw | [**GoMLX `V4-2bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-2bpw) *(VLM)* | **10.08 GB** | **0.1638** | **1.538** | **86.6%** | **535 tok/s** | **18.6 tok/s** |
| 2-bpw | Unsloth `UD-Q2_K_XL` (GGUF, text-only) | 9.95 GB | 0.0654 | 0.631 | 91.3% | 379 tok/s | 21.7 tok/s |
| 2-bpw | `oQ2` (TensorFold) | 11.32 GB | 0.8187* | 4.405 | 69.2% | 446 tok/s | 23.2 tok/s |
| 2-bpw | MLX `Q2` (`gs=64`) | 10.01 GB | 0.9594* | 5.352 | 67.7% | 430 tok/s | 23.1 tok/s |
| 4-bpw | [**GoMLX `V4-4bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-4bpw) *(VLM+MTP)* | **17.58 GB** | **0.0060** *(A16: 0.0060)* | **0.048** | **97.1%** | **511 tok/s** | **14.8 tok/s** |
| 4-bpw | Unsloth `UD-Q4_K_XL` (GGUF, text-only) | 17.66 GB | 0.0045 | 0.045 | 97.7% | 346 tok/s | 14.7 tok/s |
| 4-bpw | `oQ4e-mtp` | 17.54 GB | 0.0096 | 0.081 | 96.8% | 479 tok/s | 15.6 tok/s |
| 4-bpw | MLX `Q4` (`gs=64`) | 16.52 GB | 0.0254 | 0.209 | 94.5% | 464 tok/s | 16.0 tok/s |
| 8-bpw | [**GoMLX `V4-8bpw`**](https://huggingface.co/arnavprabhu/Qwen3.8-27B-GoMLX-V4-8bpw) *(VLM+MTP)* | **28.39 GB** | **0.00064** *(A16)* / `0.00087` | **0.0056** | **99.55%** *(A16)* | **708 tok/s** | **9.8 tok/s** |
| 8-bpw | `oQ8e-mtp` | 30.02 GB | 0.00062 | 0.0045 | 99.22% | 467 tok/s | 9.2 tok/s |
| 8-bpw | MLX `Q8` (`gs=64`) | 29.61 GB | 0.00093 | 0.0069 | 99.44% | 482 tok/s | 9.3 tok/s |
| 8-bpw | Unsloth `Q8_0` (GGUF, text-only) | 29.05 GB | 0.00046 | 0.0041 | 99.27% | 398 tok/s | 9.7 tok/s |

---

## Quickstart with GoMLX

This checkpoint uses the **`gomlx_sym_block_int`** format (auto-detected by [GoMLX](https://github.com/arnavprabhu/GoMLX) via `config.json`).

```bash
# 1. Install GoMLX with native Metal 4 NAX kernels (full Xcode recommended; or `make install-no-kernels`)
git clone https://github.com/arnavprabhu/GoMLX.git
cd GoMLX
make install

# 2. Download this model into your oMLX model directory
huggingface-cli download arnavprabhu/Qwen3.8-27B-GoMLX-V4-2bpw --local-dir ~/.omlx/models/Qwen3.8-27B-GoMLX-V4-2bpw

# 3. Serve OpenAI & Anthropic APIs on http://localhost:8000 (Web UI at /admin)
omlx serve --model-dir ~/.omlx/models
```

---

## Technical Details & Credits

- **GoMLX Quantization Spec:** [docs/SYM_BLOCK_INT.md](https://github.com/arnavprabhu/GoMLX/blob/main/docs/SYM_BLOCK_INT.md)
- **Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache 2.0)
- **Upstream Server:** [jundot/omlx](https://github.com/jundot/omlx) (Apache 2.0)
