---
license: gemma
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: exllamav3
pipeline_tag: image-text-to-text
tags:
- exl3
- exllamav3
- exl3-sc
- superbolt
- kld-verified
---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/overview_dark.png">
  <img alt="SuperBolt Gemma 4 26B A4B IT EXL3-SC release overview" src="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/overview_light.png" width="900">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/quality_frontier_dark.png">
  <img alt="Gemma 4 26B A4B IT EXL3-SC KLD and Top-1% match frontier" src="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/quality_frontier_light.png" width="900">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/vram_kv_dark.png">
  <img alt="Gemma 4 26B A4B IT EXL3-SC weight footprint and available KV cache" src="https://huggingface.co/superbolt-labs/gemma-4-26B-A4B-it-EXL3/resolve/main/assets/vram_kv_light.png" width="900">
</picture>

# Gemma 4 26B A4B IT — SuperBolt EXL3-SC

## Overview

Convex-optimal **SuperBolt EXL3-SC (`hq2`)** quantizations of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`30` layers, `128` routed experts, `8` active, multimodal vision) allocated via LDLQ-shaped per-tensor KL sensitivity (`sc_trace` → `sc_measure --shaped` → `sc_optimize --alpha 2.0`), preserving 6-bit embeddings, `lm_head`, and vision tower. Gemma is provided under and subject to the Gemma Terms of Use.

- **Model Family Collection:** [SuperBolt Labs `gemma-4-26B-A4B-it` Collection](https://huggingface.co/collections/superbolt-labs/gemma-4-26b-a4b-it-6b2ebaa67ab2b278c1abc60b)
- **Serving Recipes & Launchers:** [`superbolt-labs/recipes`](https://github.com/superbolt-labs/recipes/tree/main/models/google/gemma-4-26b-a4b-it)

## Quality Frontier & Available KV Cache Matrix

BF16 Reference: `50.90 GiB` VRAM · `PPL 1.1776` · Noise floor KLD `0.00075` / Top-1 `99.43%`.

| HF Branch | Weight VRAM | PPL | Mean KLD (nats) | Top-1% Match | Avail KV (`3090` / `5090` · Q8) | Min GPU |
|---|---:|---:|---:|---:|---|---|
| `main` (`4.00bpw_hq2_sc`) | `13.64 GiB` | `1.1856` | **`0.00712`** | **`98.22%`** | `8.9G` (`838K`) / `16.9G` (`1.65M`) | 16 GiB |
| `3.50bpw` | `11.99 GiB` | `1.1924` | **`0.01330`** | **`97.76%`** | `10.5G` (`1.02M`) / `18.5G` (`1.81M`) | 16 GiB |
| `3.00bpw` | `10.54 GiB` | `1.2054` | **`0.02411`** | **`96.82%`** | `12.0G` (`1.16M`) / `20.0G` (`1.95M`) | 12 GiB |
| `2.50bpw` | `8.90 GiB` | `1.2360` | **`0.04814`** | **`95.42%`** | `13.6G` (`1.33M`) / `21.6G` (`2.12M`) | 12 GiB |

> **KV Cache Math (Q8_0 KV):** 5 global full-attention layers (25 sliding-window layers capped at w=1024) (`10.62 KiB/tok` in `Q8_0` KV; `20.00 KiB/tok` BF16, `5.62 KiB/tok` Q4_0). Native single-request context cap is `256K`; larger token totals reflect total pooled KV capacity across concurrent streams.

## Quick Start

### ExLlamaV3 / TabbyAPI
```bash
# Default branch (main = 4.00bpw_hq2_sc), or pass --revision 3.50bpw / 3.00bpw / 2.50bpw
hf download superbolt-labs/gemma-4-26B-A4B-it-EXL3 --revision main --local-dir ./gemma-4-26B-A4B-it-EXL3
```

### vLLM (`yeasah/vllm-exl3-plugin` · NVIDIA sm_80+)
```bash
vllm serve superbolt-labs/gemma-4-26B-A4B-it-EXL3 --revision main --kv-cache-dtype fp8
```

### SGLang (`sybil-solutions/trellis-serve` · `sglang-exl3`)
```bash
python3 -m sglang.launch_server --model-path ./gemma-4-26B-A4B-it-EXL3 --quantization exl3 --kv-cache-dtype fp8_e4m3 --port 8000
```

## Acknowledgments & Citations

- Base model: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it). Gemma is provided under and subject to the Gemma Terms of Use.
- EXL3 quantization & sensitivity-calibrated optimization: [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- Quantization & KLD verification: [SuperBolt Labs](https://huggingface.co/collections/superbolt-labs/gemma-4-26b-a4b-it-6b2ebaa67ab2b278c1abc60b).
