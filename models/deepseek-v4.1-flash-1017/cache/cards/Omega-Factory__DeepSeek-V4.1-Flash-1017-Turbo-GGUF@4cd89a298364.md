---
license: mit
license_link: https://opensource.org/license/mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
repo_description: "Compressed GGUF Q4_K_M weights (v3.0) for deepseek-ai/DeepSeek-V4.1-Flash-1017. Fits evaluated host (8x NVIDIA H200); context length 1048576."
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

# DeepSeek-V4.1-Flash-1017-Turbo (GGUF) — v3.0

[![Omega Factory Verified Model Card](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![Benchmarks & Receipts](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f766e?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-mit-475569?style=flat)](https://opensource.org/license/mit)

- **Footprint:** 698.85 GB → **369.55 GB** (47.1% smaller, 8 shards) · Included quantizations: `Q8_0`, `Q4_K_M`, `Q2_K`.
- **Base & Modalities:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (rev `08c8657f0229`) · Text
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1).

## Precision & Accuracy Matrix (v3.0)

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Decode Speed | Status | SHA-256 (Shard 1) |
|---|---:|---|---:|---:|---:|---:|---|---|
| Base-BF16 | 698.85 GB | 1.00x | 97.50% (+0.00 pp) | 97.50% (+0.00 pp) | 59.50% (+0.00 pp) | 60.61 tok/s | Baseline Ground Truth | — |
| Q8_0 | 446.51 GB | 1.57x | 96.00% (-1.50 pp) | 96.00% (-1.50 pp) | 63.00% (+3.50 pp) | 65.51 tok/s | Near-Lossless | `a731fdd4037728cf…` |
| Q4_K_M (recommended) | 369.55 GB | 1.89x | 97.00% (-0.50 pp) | 97.50% (+0.00 pp) | 61.00% (+1.50 pp) | 72.30 tok/s | Recommended | `640c21bbe4203abe…` |
| Q2_K | 297.11 GB | 2.35x | 95.00% (-2.50 pp) | 91.50% (-6.00 pp) | 52.00% (-7.50 pp) | 73.42 tok/s | Constrained Edge | `82eda1bef8f32f5f…` |

> Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

## Release History

- **v3.0 (current `main`, tag `v3.0`):** Rebuilt with balanced multi-domain calibration, 20.8% expert pruning (`384 -> 304`), post-prune calibration, and native MXFP4-first quantization across all three rungs (`Q8_0`, `Q4_K_M`, `Q2_K`). `Q4_K_M` shrank another 12.04 GB (`381.59 GB -> 369.55 GB`), reached **72.30 tok/s**, and recovered **+5.00 pp on GSM8K** (`92.50% -> 97.50%`, exact parity with Base-BF16) for **85.17%** overall N=600 accuracy. `Q2_K` jumped **+4.33 pp overall** (`75.17% -> 79.50%`, MATH-500 +8.50 pp) by preserving native MXFP4 expert weights without double-quantization.
- **v2.0 (tag `v2.0`, commit `2209e98df619`):** Activation-guided pruning (`384 -> 320`), `Q4_K_M` 381.59 GB (84.17% overall, 71.41 tok/s). Preserved immutably at git tag `v2.0`.
- **v1.0 (tag `v1.0`, commit `63a36a93e04b`):** Initial release. Preserved immutably at git tag `v1.0`.

## Quickstart & How to Run

```sh
llama-cli -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99
llama-server -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99 --port 8080
ollama run hf.co/Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF
```

## Recommended Sampling Parameters

| Usage Mode | Parameters | Notes |
|---|---|---|
| **Deterministic Eval (Benchmarks)** | `temperature = 0.0`, `seed = 42` | Greedy decoding used for paired benchmark evaluation. |
| **Interactive Chat** | `temperature = 0.6–0.7`, `min_p = 0.01` | Use upstream base model defaults for interactive chat. |
| **GPU Offload** | `-ngl 99 -fa on` | Offload all layers to GPU with Flash Attention enabled. |

## Model Architecture Specifications

| Parameter | Value |
|---|---|
| Architecture | moe |
| Layers | 40 |
| Routed experts | 384 -> 304 (top-6) |

## Paired Evaluation Details (v3.0 `Q4_K_M` vs. `Base-BF16`)

Evaluated on the exact same 600 prompts (`ARC-MC 200 + GSM8K 200 + MATH-500 200`), `llama-server` commit `2ce91a907516`, `8x NVIDIA H200`, `ctx_size=32768`, `temperature=0.0`, `seed=42`, `enable_thinking=False`:

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| ARC-MC | 97.50% | 97.00% | -0.50 pp | [-2.20, 1.20] |
| GSM8K | 97.50% | 97.50% | +0.00 pp | [-1.96, 1.96] |
| MATH-500 | 59.50% | 61.00% | +1.50 pp | [-2.29, 5.29] |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | arc_challenge | 194 | 195 | 200 | 2 | 1 | -0.50 pp |
| Q4_K_M | gsm8k | 195 | 195 | 200 | 2 | 2 | +0.00 pp |
| Q4_K_M | math500 | 122 | 119 | 200 | 6 | 9 | +1.50 pp |
| Q8_0 | arc_challenge | 192 | 195 | 200 | 3 | 0 | -1.50 pp |
| Q8_0 | gsm8k | 192 | 195 | 200 | 3 | 0 | -1.50 pp |
| Q8_0 | math500 | 126 | 119 | 200 | 5 | 12 | +3.50 pp |
| Q2_K | arc_challenge | 190 | 195 | 200 | 7 | 2 | -2.50 pp |
| Q2_K | gsm8k | 183 | 195 | 200 | 14 | 2 | -6.00 pp |
| Q2_K | math500 | 104 | 119 | 200 | 24 | 9 | -7.50 pp |

## How to Read These Benchmarks

- **Smaller footprint, not new capabilities:** compression reduces disk/memory size; small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over BF16.
- **What the 95% confidence interval means:** a CI crossing zero on a 200-item paired eval means the build cannot be statistically separated from BF16 at this sample size, not proof of identical behavior on every prompt.
- **Why we show McNemar flips (Broke / Fixed):** overall accuracy can hide prompt-level churn; showing both counts lets users see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

This build was produced by **pruning experts from** the base model, calibrating the pruned checkpoint, and quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Base revision: `08c8657f02291e11b6f6b63e0e16014f8e748518`.
Primary-build results were measured on `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf`, sha256 `640c21bbe4203abe4fbd6cbefe8d5c513dfb8aafd57b84655cb90416aae7d1f2`.
Exact primary shard size (shard 1 of 8): 548,775,264 bytes (total across all 8 `Q4_K_M` shards: 369,546,991,744 bytes / 369.55 GB).

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf` | primary | GGUF Q4_K_M | 548,775,264 | `640c21bbe4203abe4fbd6cbefe8d5c513dfb8aafd57b84655cb90416aae7d1f2` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00002-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 135,172,021,792 | `c7957bddc4ff16181668becfa03f64dac5613a2eb9bd7535191b8ef56016868b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00003-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 43,273,170,240 | `c0135c40d2d8bd9151587777f31790716aa8f22eeb89618dd757e6e45ae53d51` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00004-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,831,339,712 | `98cce89fdfa2ebf45f2bc79c64a651f7e40b3d7b357d75197890acdb717475ed` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00005-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,663,473,408 | `43b861f6e38d7f1cb9c9118a6032dd5fb4f85c2e9f52b5096d0fdb0f057ca3ea` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00006-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,730,559,872 | `e45eb560df3606124ae2d84f16bd295a1db327c630bb6bd85066f229dda2d068` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00007-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,736,806,368 | `c91e375a44f844a73377c4ab312816dce3fed0ae270036b14810999ed10510cf` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00008-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 11,590,845,088 | `efe604de45d367312bf9bb451c39814cfca1082d7e8cccbfb23829dccc2e1064` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00001-of-00008.gguf` | quant_rung | GGUF Q8_0 | 709,082,464 | `a731fdd4037728cf2c66e268e7d0ddc45d00db02f891eaa9d66124328e91294b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00002-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 208,902,215,392 | `ad5b5b48b7e8b60d0c09d770591669d2ede011ce3e9caecc0687f76952f5a970` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00003-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,198,030,656 | `508a6fd685828ac4e5225b18baef04411ed9278110e8121ca945aacac8f9464f` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00004-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,372,006,848 | `5e2ea00cb309130f0807ba77bb772b069714620d5cd2905b1ecbeeedb267b90d` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00005-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,331,623,520 | `7d4e4d1d9b632a1aa8b5b05d03e8a282b1490574d6971c3529e43bf4ee8831df` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00006-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,193,090,400 | `a0d439a4e57c7d2da82fbb6ef97d2a34066696626bf9eac702dfce0a7f543ee4` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00007-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,193,592,160 | `93ba2bb00671c02a10cba4d8408a810351c3430282a51c6a421a759ef2951896` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00008-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 19,608,999,104 | `35ebcd3ccd0f69367139ad02313683c38eca6d72386783d5ddac41b93a513b50` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00001-of-00008.gguf` | quant_rung | GGUF Q2_K | 548,775,264 | `82eda1bef8f32f5fbe8bb2455901e463d8eb8cba937e863041b1686fddd56c13` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00002-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 64,513,919,616 | `c5b056d3928ccd08d7d79c3a18d0c7f395a65c2ccd5adcd34ebcf24daec0754f` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00003-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 44,697,843,776 | `fe363f60f6d12fd5656aaab5b2ba522fe734726f836a4633bbc30cf7052506d9` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00004-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 44,478,249,056 | `4b1862af7eb81fffb18641b09e28856e746e8b2bc9d744e048b5d94fa5084918` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00005-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 44,428,424,800 | `cb8d6909757666e60e8e750e7580d08d30cb6409731927b3cffc176abfac6df0` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00006-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 44,387,414,656 | `e69ca45c3a8ce1c3edbe31b1ae794cb5b9428c92a351ac7b0c4ec6aef537b449` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00007-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 44,423,068,032 | `3a749bce7947ae5419ebce0c718161d1ab5a5133545515c3e63d37e2c1f317f7` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00008-of-00008.gguf` | quant_rung_shard | GGUF Q2_K | 9,628,758,560 | `459a226f335fc2fe82412734058b64a91432dcf384cab85ae1b949a0de4994d0` |
