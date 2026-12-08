---
license: mit
license_link: https://opensource.org/license/mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
repo_description: "Compressed GGUF Q4_K_M weights for deepseek-ai/DeepSeek-V4.1-Flash-1017 (439308048336 parameters). Fits evaluated host (8x NVIDIA H200); context length 1048576."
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

# DeepSeek-V4.1-Flash-1017-Turbo (GGUF)

[![Omega Factory Verified Model Card](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![Benchmarks & Receipts](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f766e?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-mit-475569?style=flat)](https://opensource.org/license/mit)

- **Footprint:** 698.85 GB → **356.37 GB** (49.0% smaller, 8 shards) · Included quantizations: `Q8_0`, `Q4_K_M`, `Q2_K`.
- **Base & Modalities:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (rev `08c8657f0229`) · Text
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1).

## Precision & Accuracy Matrix

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Status | SHA-256 |
|---|---:|---|---:|---:|---:|---|---|
| Base-BF16 | 698.85 GB | 1.00x | 96.50% (+0.00 pp) | 96.50% (+0.00 pp) | 60.00% (+0.00 pp) | Baseline Ground Truth | cd14da2414f52dccd2189d2a957a81b6e5fc84367a69d6769b943846384c8d2f |
| Q8_0 | 458.55 GB | 1.52x | 97.00% (+0.50 pp) | 96.50% (+0.00 pp) | 56.50% (-3.50 pp) | Near-Lossless | 3b81a4c8e0be1384b1a03c47aecb4d59d050fd8d2310f005c9650af7fca47c85 |
| Q4_K_M (recommended) | 356.37 GB | 1.96x | 97.50% (+1.00 pp) | 96.50% (+0.00 pp) | 59.50% (-0.50 pp) | Recommended | 3f46b1b834f8de9ee9535dcf99aa5819ec24b6ebffda505b9fc07659c828b2dd |
| Q2_K | 235.05 GB | 2.97x | 97.50% (+1.00 pp) | 95.50% (-1.00 pp) | 56.00% (-4.00 pp) | Constrained Edge | 70928451b75cc2ff8bff739b0374e3cfeaa6e89b1e7eea83b3e3ae9d9479f4e6 |

> Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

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
| Routed experts | 384 -> 320 (top-6) |

## Paired Evaluation Details

**Unchanged within measurement error:**

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| ARC-MC | 96.50% | 97.50% | +1.00 pp | [-0.96, 2.96] |
| GSM8K | 96.50% | 96.50% | +0.00 pp | [-1.96, 1.96] |
| MATH-500 | 60.00% | 59.50% | -0.50 pp | [-5.21, 4.21] |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | arc_challenge | 195 | 193 | 200 | 1 | 3 | +1.00 pp |
| Q4_K_M | gsm8k | 193 | 193 | 200 | 2 | 2 | +0.00 pp |
| Q4_K_M | math500 | 119 | 120 | 200 | 12 | 11 | -0.50 pp |
| Q8_0 | arc_challenge | 194 | 193 | 200 | 2 | 3 | +0.50 pp |
| Q8_0 | gsm8k | 193 | 193 | 200 | 2 | 2 | +0.00 pp |
| Q8_0 | math500 | 113 | 120 | 200 | 16 | 9 | -3.50 pp |
| Q2_K | arc_challenge | 195 | 193 | 200 | 2 | 4 | +1.00 pp |
| Q2_K | gsm8k | 191 | 193 | 200 | 4 | 2 | -1.00 pp |
| Q2_K | math500 | 112 | 120 | 200 | 16 | 8 | -4.00 pp |

## How to Read These Benchmarks

- **Smaller footprint, not new capabilities:** compression reduces disk/memory size; small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over BF16.
- **What the 95% confidence interval means:** a CI crossing zero on a 200-item paired eval means the build cannot be statistically separated from BF16 at this sample size, not proof of identical behavior on every prompt.
- **Why we show McNemar flips (Broke / Fixed):** overall accuracy can hide prompt-level churn; showing both counts lets users see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

This build was produced by **pruning experts from** the base model and then quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Base revision: `08c8657f02291e11b6f6b63e0e16014f8e748518`.
Primary-build results were measured on `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf`, sha256 `3f46b1b834f8de9ee9535dcf99aa5819ec24b6ebffda505b9fc07659c828b2dd`.
Exact primary shard size (shard 1 of 8): 548,775,296 bytes (total across all 8 `Q4_K_M` shards: 356,368,819,296 bytes / 356.37 GB).

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf` | primary | GGUF Q4_K_M | 548,775,296 | `3f46b1b834f8de9ee9535dcf99aa5819ec24b6ebffda505b9fc07659c828b2dd` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00001-of-00008.gguf` | quant_rung | GGUF Q8_0 | 709,082,496 | `3b81a4c8e0be1384b1a03c47aecb4d59d050fd8d2310f005c9650af7fca47c85` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00002-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 208,902,215,392 | `ad5b5b48b7e8b60d0c09d770591669d2ede011ce3e9caecc0687f76952f5a970` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00003-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,388,331,712 | `2b2e41ae215a9294f5c6f69f4f289511addf3d953674520fa3584f355a097b3f` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00004-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,556,061,248 | `045e6ba7c9d639e6749c853823d417e7d6c54c9868b6e7384d6f7ec4e123e359` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00005-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,386,319,328 | `9134cfc04bb71d19e3447cca5138a130446fa96f10632b05e18afd44fbb2206a` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00006-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,377,646,560 | `4bbcd4bb7ae519704b81ec9e349fbc817fc9dd5a12f5f973fc733a5e15b8cb4b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00007-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,383,391,328 | `662c60fb66bdd8c98b714cb9076c6cd2055b471516ebf1e8ac5c86f08bfa1a19` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00008-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 30,851,114,496 | `f78ace71c172524d98239df5f6501c6ff0863d76499edba19a52235c3d4d72e5` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00001-of-00006.gguf` | quant_rung | GGUF Q2_K | 548,775,296 | `70928451b75cc2ff8bff739b0374e3cfeaa6e89b1e7eea83b3e3ae9d9479f4e6` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00002-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 64,513,919,616 | `967ece09a143fd1d30ddb6d1c4f64ddfd90a2abc64b56f69bede6c81d3309fe1` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00003-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 43,535,692,448 | `f071a58c2332a4ebdfa8b1fcc16583d7219ea37db135a706995a497952a7c3d9` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00004-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 43,843,209,504 | `4db1beb47a1ea521bb9b1ede128084d33f3aba3539b5d979b5c8070c86c463d6` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00005-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 44,754,316,608 | `d6121bd033b43fe12a679194b1d2e495c9df303f379baa09147affe355eae2e0` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00006-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 37,850,574,592 | `28d02c29d0712196b50c50ff09863b650cbe5f15d00146d2a51a6d395e83e340` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00002-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 110,595,290,592 | `db3215c5a867c1f197bab45b30edd4a5774d1fc8639c26919d1825222963c89a` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00003-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 43,354,814,656 | `55bbd1ff061b85e6579fb28256297ca30e52a024a603e7291234ad11d4a1e484` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00004-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,920,142,016 | `a59361d0a4bd7997cab03d883307366945417e1802fe35540600f7bac0bfe566` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00005-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,833,772,256 | `60845a34d844ac61be4fcab14b1be164ec6bdf0428d9d64ab0b0ae34f61a4af7` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00006-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,900,493,536 | `48ed7848484ca1eff721a5bc1ce39b4c3a0b100e4f45ac66333f16eb1c601807` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00007-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,828,687,456 | `8e8a05e8253a28d3e2e13e28aba9b617e5cc24918160b937999bba7179d9eea8` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00008-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 22,386,843,488 | `2a4674b26ed091a2421580e2a2eb3b5c0bfa58b98c04bc7063df065a1303ec0e` |

> Multi-part GGUF shards (`-00001-of-0000N.gguf` .. `-0000N-of-0000N.gguf`): download all shards for a quantization into the same directory and pass shard `00001` to `llama-server -m`.

## License and Attribution

Base model license: mit.

## Scope & Limitations

No claim is made that lost capability can be restored.

## Contact & Issue Reporting

Report issues via the [release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1), [Omega Factory](https://omega-factory.ai), or the [Hugging Face organization](https://huggingface.co/Omega-Factory).

