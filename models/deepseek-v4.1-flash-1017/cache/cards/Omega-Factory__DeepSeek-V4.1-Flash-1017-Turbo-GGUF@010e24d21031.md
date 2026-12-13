---
license: mit
license_link: https://opensource.org/license/mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
repo_description: "Compressed GGUF Q4_K_M weights (v4.0) for deepseek-ai/DeepSeek-V4.1-Flash-1017. Fits evaluated host (8x NVIDIA H200); context length 1048576."
tags:
  - omega-factory
  - gguf
  - llama-cpp
  - moe
  - compressed
  - quantized
  - deepseek
language:
  - en
---

# DeepSeek-V4.1-Flash-1017-Turbo (GGUF) — v4.0

[![Omega Factory Verified Model Card](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![Benchmarks & Receipts](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f766e?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-mit-475569?style=flat)](https://opensource.org/license/mit)

- **Footprint:** 698.85 GB → **357.50 GB** (48.8% smaller, 7 shards) · Included quantizations: `Q8_0`, `Q4_K_M`, `Q2_K`.
- **Base & Modalities:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (rev `08c8657f0229`) · Text
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1).

## Precision & Accuracy Matrix (v4.0)

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Decode Speed | Status | SHA-256 (Shard 1) |
|---|---:|---|---:|---:|---:|---:|---|---|
| Base-BF16 | 698.85 GB | 1.00x | 97.50% (+0.00 pp) | 97.50% (+0.00 pp) | 59.50% (+0.00 pp) | 60.63 tok/s | Baseline Ground Truth | — |
| Q8_0 | 434.46 GB | 1.61x | 97.50% (+0.00 pp) | 98.50% (+1.00 pp) | 58.50% (-1.00 pp) | 67.07 tok/s | Near-Lossless | `cc88280cf57299c7…` |
| Q4_K_M (recommended) | 357.50 GB | 1.95x | 98.00% (+0.50 pp) | 98.00% (+0.50 pp) | 59.00% (-0.50 pp) | 75.20 tok/s | Recommended | `0867ab15c385e3c7…` |
| Q2_K | 332.35 GB | 2.10x | 97.50% (+0.00 pp) | 97.50% (+0.00 pp) | 59.00% (-0.50 pp) | 73.67 tok/s | Constrained Edge | `153e80cb3fb2c492…` |

> Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

## Release History

- **v4.0 (current `main`, tag `v4.0`):** Rebuilt with balanced 4-domain 128K-token calibration, 25.0% expert pruning (`384 -> 288`), post-prune calibration, and importance-matrix-guided mixed-precision quantization across all three rungs (`Q8_0`, `Q4_K_M`, `Q2_K`). `Q4_K_M` shrank another 12.05 GB (`369.55 GB -> 357.50 GB`, 7 shards), reached **75.20 tok/s** (+24.0% vs Base-BF16), and scored **85.00%** overall N=600 accuracy (exceeding Base-BF16 84.83%). `Q2_K` preserves higher precision on attention, shared experts, router gates, output head, and token embeddings for **84.67%** overall N=600 accuracy at 332.35 GB.
- **v3.0 (tag `v3.0`, commit `4cd89a298364`):** 20.8% expert pruning (`384 -> 304`), `Q4_K_M` 369.55 GB (85.17% overall, 72.30 tok/s). Preserved immutably at git tag `v3.0`.
- **v2.0 (tag `v2.0`, commit `2209e98df619`):** Activation-guided pruning (`384 -> 320`), `Q4_K_M` 381.59 GB (84.17% overall, 71.41 tok/s). Preserved immutably at git tag `v2.0`.
- **v1.0 (tag `v1.0`, commit `63a36a93e04b`):** Initial release. Preserved immutably at git tag `v1.0`.

## Quickstart & How to Run

```sh
llama-cli -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99 -fa on
llama-server -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99 -fa on --port 8080
# Hybrid 1-2 GPU + high-RAM workstation (keep attention/shared layers on GPU, routed experts in RAM):
llama-server -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q2_K -ngl 99 -ot "exps=CPU" -fa on --port 8080
ollama run hf.co/Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF
```

## Recommended Sampling Parameters

| Usage Mode | Parameters | Notes |
|---|---|---|
| **Deterministic Eval (Benchmarks)** | `temperature = 0.0`, `seed = 42` | Greedy decoding used for paired benchmark evaluation. |
| **Interactive Chat** | `temperature = 0.6–0.7`, `min_p = 0.01` | Use upstream base model defaults for interactive chat. |
| **GPU Offload** | `-ngl 99 -fa on` | Offload all layers to GPU with Flash Attention enabled. |
| **Hybrid GPU + High-RAM Rig** | `-ngl 99 -ot "exps=CPU" -fa on` | Keeps attention, routers, and shared experts on 1–2 GPUs while streaming routed experts from host RAM. |

## Model Architecture Specifications

| Parameter | Value |
|---|---|
| Architecture | moe |
| Layers | 40 |
| Routed experts | 384 -> 288 (top-6) |

## Paired Evaluation Details (v4.0 `Q4_K_M` vs. `Base-BF16`)

Evaluated on the exact same 600 prompts (`ARC-MC 200 + GSM8K 200 + MATH-500 200`), `llama-server` commit `e578dffa8a57`, `8x NVIDIA H200`, `ctx_size=65536`, `temperature=0.0`, `seed=42`, `enable_thinking=False`:

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| ARC-MC | 97.50% | 98.00% | +0.50 pp | [-1.20, 2.20] |
| GSM8K | 97.50% | 98.00% | +0.50 pp | [-0.48, 1.48] |
| MATH-500 | 59.50% | 59.00% | -0.50 pp | [-4.03, 3.03] |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | arc_challenge | 196 | 195 | 200 | 1 | 2 | +0.50 pp |
| Q4_K_M | gsm8k | 196 | 195 | 200 | 0 | 1 | +0.50 pp |
| Q4_K_M | math500 | 118 | 119 | 200 | 7 | 6 | -0.50 pp |
| Q8_0 | arc_challenge | 195 | 195 | 200 | 2 | 2 | +0.00 pp |
| Q8_0 | gsm8k | 197 | 195 | 200 | 0 | 2 | +1.00 pp |
| Q8_0 | math500 | 117 | 119 | 200 | 7 | 5 | -1.00 pp |
| Q2_K | arc_challenge | 195 | 195 | 200 | 2 | 2 | +0.00 pp |
| Q2_K | gsm8k | 195 | 195 | 200 | 1 | 1 | +0.00 pp |
| Q2_K | math500 | 118 | 119 | 200 | 9 | 8 | -0.50 pp |

## How to Read These Benchmarks

- **Smaller footprint, not new capabilities:** compression reduces disk/memory size; small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over BF16.
- **What the 95% confidence interval means:** a CI crossing zero on a 200-item paired eval means the build cannot be statistically separated from BF16 at this sample size, not proof of identical behavior on every prompt.
- **Why we show McNemar flips (Broke / Fixed):** overall accuracy can hide prompt-level churn; showing both counts lets users see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

This build was produced by **pruning experts from** the base model, calibrating the pruned checkpoint, and quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Base revision: `08c8657f02291e11b6f6b63e0e16014f8e748518`.
Primary-build results were measured on `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00007.gguf`, sha256 `0867ab15c385e3c7d77f2b2828574c5d6d6a7a0ab3dde5b7575972eed1001e47`.
Exact primary shard size (shard 1 of 7): 548,775,488 bytes (total across all 7 `Q4_K_M` shards: 357,501,469,920 bytes / 357.50 GB).

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00007.gguf` | primary | GGUF Q4_K_M | 548,775,488 | `0867ab15c385e3c7d77f2b2828574c5d6d6a7a0ab3dde5b7575972eed1001e47` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00002-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 135,172,021,792 | `74bbffae8e83f3c008baaf7de49c1017200b6a9f3d020506dd6a0247a0cadfe8` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00003-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,780,400,256 | `a0501f76eefd0bc2cc19da4fb49b67333e93eac51d0bde2c49d80366774065f7` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00004-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,336,949,408 | `7a35df416fd39d98bf00f3d66b5d7db28afbdc5284725def0da03d3913bd5c77` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00005-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,243,840,256 | `12f764be32b8992b1407a3e2d70bed330af8a5f34ca02901fc194e03cde425f0` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00006-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,245,367,424 | `ef4fed9c48d999f8f8be377ccd4f4c25b67b0e63cb08f34c0947382d1cf73e4b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00007-of-00007.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,174,115,296 | `8dc0dd69c34dff1d75e4c5b8cce400cfb805f7e1426f53237eb3fd6f9966dadb` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00001-of-00008.gguf` | quant_rung | GGUF Q8_0 | 709,082,688 | `cc88280cf57299c79be4d219c998b6fad41df4c938519313da5bc02ab183beda` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00002-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 208,902,215,392 | `ad5b5b48b7e8b60d0c09d770591669d2ede011ce3e9caecc0687f76952f5a970` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00003-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,813,108,288 | `c53a0322f265e852ddaeddd126861cf07b6ce6fdc4bb28f0a55bdf31a51b325c` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00004-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,939,653,472 | `5967d63ac99115e3d2177a3ee5a2bfb4a01f73ddecfe4e2c40d0dfa13e196bcf` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00005-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,758,281,472 | `2c3a1e4a59b402030153d6502cf151a4d790c1e8be614ab1b192e60d753a680b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00006-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,761,168,512 | `7db457455fa0406487014d60e0dd036d2e82fcab50994e09fcb2d30a0818b65d` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00007-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,761,168,512 | `3ebd87b7e04377a4bbaf1a06222241e6b6dc77e7147656c4636d5e465c322306` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00008-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 1,818,440,544 | `0a55faea792cd0123415aa4eb07fd94c8755bd881fa9ed291df119b3ce2c0533` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00001-of-00007.gguf` | quant_rung | GGUF Q2_K | 548,775,488 | `153e80cb3fb2c4925ad4abf145358ccd33c961b41a6a8f517c27bbc2bab3d01b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00002-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 110,595,290,592 | `342b6ee30a33f02fcef1d261ec7e700907f8b114370ebe90c228339f686a8c1b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00003-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 44,518,873,216 | `3d358193bd8baaa50151fa3498b41a6b872a41c2023dc6a8d0c0521541beea9d` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00004-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 44,230,519,968 | `6a755a847046e7b229ebc2684021f91456c8fff806a90a40617d9ea012ca0ec2` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00005-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 44,174,313,216 | `235edaa5c139f27eb3db66f44499d1bdfc8b90d01d4901eb33c5b9f12d3e5f26` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00006-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 44,175,801,984 | `e1ffb3c4a7766a531fc79920973db97962ebc9104f3c83dd918799e6c7cb0fba` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00007-of-00007.gguf` | quant_rung_shard | GGUF Q2_K | 44,104,549,856 | `5e2fbd1766a8db71ff5ac22e66144aa0ce33561e6f5c5bc8b8e9b4beebd8b31c` |
