---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
repo_description: "Compressed GGUF Q4_K_M weights for Qwen/Qwen3.8-27B (24840146160 parameters). Fits evaluated host (NVIDIA H200); context length 262144."
tags:
  - omega-factory
  - gguf
  - llama-cpp
  - dense
  - compressed
  - quantized
  - multimodal
  - qwen3
language:
  - en
---

# Qwen3.8-27B-Turbo (GGUF)

[![Omega Factory Verified Model Card](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1) [![Benchmarks & Receipts](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f766e?style=flat)](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-apache--2.0-475569?style=flat)](https://www.apache.org/licenses/LICENSE-2.0)

- **Footprint:** 54.66 GB → **18.68 GB** (65.8% smaller) · Included quantizations: `Q8_0`, `Q4_K_M`, `Q3_K_M`.
- **Base & Modalities:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (rev `37561816e66b`) · Text + Vision (companion `Qwen3.8-27B-Turbo-mmproj-BF16.gguf` included)
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1).

## Precision & Accuracy Matrix

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Status | SHA-256 |
|---|---:|---|---:|---:|---:|---|---|
| Base-BF16 | 54.66 GB | 1.00x | 93.50% (+0.00 pp) | 89.50% (+0.00 pp) | 28.00% (+0.00 pp) | Baseline Ground Truth | 5f711b8a1ff573abc2c2740cf5b5f671a758dd09482ea3e5e596f266715ae185 |
| Q8_0 | 25.92 GB | 2.11x | 97.00% (+3.50 pp) | 89.50% (+0.00 pp) | 21.50% (-6.50 pp) | Near-Lossless | e7f7d0fd743e31ffca08d9d8ba676dfb4e01284c3e80fbe0c5a6a8cbf83a8fd8 |
| Q4_K_M (recommended) | 18.68 GB | 2.93x | 97.00% (+3.50 pp) | 89.00% (-0.50 pp) | 29.00% (+1.00 pp) | Recommended | 30de9f64c08d3877fddac071498f32d34bef9f19581ed0d62d106d914773a2a9 |
| Q3_K_M | 15.95 GB | 3.43x | 98.00% (+4.50 pp) | 92.00% (+2.50 pp) | 29.00% (+1.00 pp) | Constrained Edge | 611738f7ce3f8803ad9f2750fa041d453354fd802da0fb3dc6079fdccf51c737 |

> Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

## Quickstart & How to Run

```sh
llama-cli -hf Omega-Factory/Qwen3.8-27B-Turbo-GGUF:Q4_K_M -ngl 99
llama-server -hf Omega-Factory/Qwen3.8-27B-Turbo-GGUF:Q4_K_M -ngl 99 --port 8080
ollama run hf.co/Omega-Factory/Qwen3.8-27B-Turbo-GGUF
huggingface-cli download Omega-Factory/Qwen3.8-27B-Turbo-GGUF Qwen3.8-27B-Turbo-Q4_K_M.gguf Qwen3.8-27B-Turbo-mmproj-BF16.gguf --local-dir .
llama-mtmd-cli -m Qwen3.8-27B-Turbo-Q4_K_M.gguf --mmproj Qwen3.8-27B-Turbo-mmproj-BF16.gguf --image photo.png -p "Describe this image."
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
| Architecture | dense |
| Layers | 64 |
| FFN width | 17408 -> 14848 |

## Paired Evaluation Details

**Unchanged within measurement error:**

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| GSM8K | 89.50% | 89.00% | -0.50 pp | [-4.30, 3.30] |
| MATH-500 | 28.00% | 29.00% | +1.00 pp | [-4.20, 6.20] |

**Higher than base on one run (not replicated):**

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| ARC-MC | 93.50% | 97.00% | +3.50 pp | [0.59, 6.41] |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | arc_challenge | 194 | 187 | 200 | 1 | 8 | +3.50 pp |
| Q4_K_M | gsm8k | 178 | 179 | 200 | 8 | 7 | -0.50 pp |
| Q4_K_M | math500 | 58 | 56 | 200 | 13 | 15 | +1.00 pp |
| Q8_0 | arc_challenge | 194 | 187 | 200 | 2 | 9 | +3.50 pp |
| Q8_0 | gsm8k | 179 | 179 | 200 | 7 | 7 | +0.00 pp |
| Q8_0 | math500 | 43 | 56 | 200 | 19 | 6 | -6.50 pp |
| Q3_K_M | arc_challenge | 196 | 187 | 200 | 0 | 9 | +4.50 pp |
| Q3_K_M | gsm8k | 184 | 179 | 200 | 3 | 8 | +2.50 pp |
| Q3_K_M | math500 | 58 | 56 | 200 | 16 | 18 | +1.00 pp |

## How to Read These Benchmarks

- **Smaller footprint, not new capabilities:** compression reduces disk/memory size; small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over BF16.
- **What the 95% confidence interval means:** a CI crossing zero on a 200-item paired eval means the build cannot be statistically separated from BF16 at this sample size, not proof of identical behavior on every prompt.
- **Why we show McNemar flips (Broke / Fixed):** overall accuracy can hide prompt-level churn; showing both counts lets users see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

This build was produced by **structurally pruning feed-forward layers of** the base dense model and then quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Base revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
Primary-build results were measured on `Qwen3.8-27B-Turbo-Q4_K_M.gguf`, sha256 `30de9f64c08d3877fddac071498f32d34bef9f19581ed0d62d106d914773a2a9`.
Exact artifact size: 18677294592 bytes.

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `Qwen3.8-27B-Turbo-Q4_K_M.gguf` | primary | GGUF Q4_K_M | 18,677,294,592 | `30de9f64c08d3877fddac071498f32d34bef9f19581ed0d62d106d914773a2a9` |
| `Qwen3.8-27B-Turbo-Q8_0.gguf` | quant_rung | GGUF Q8_0 | 25,921,889,792 | `e7f7d0fd743e31ffca08d9d8ba676dfb4e01284c3e80fbe0c5a6a8cbf83a8fd8` |
| `Qwen3.8-27B-Turbo-Q3_K_M.gguf` | quant_rung | GGUF Q3_K_M | 15,954,519,552 | `611738f7ce3f8803ad9f2750fa041d453354fd802da0fb3dc6079fdccf51c737` |
| `Qwen3.8-27B-Turbo-mmproj-BF16.gguf` | mmproj | GGUF BF16 | 931,145,888 | `355817f1e18d1af0c9712f65e475f02c3b0457256f8d9ae300ca25ce6c222ab3` |

## License and Attribution

Base model license: apache-2.0.

## Scope & Limitations

No claim is made that lost capability can be restored.

## Contact & Issue Reporting

Report issues via the [release page](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1), [Omega Factory](https://omega-factory.ai), or the [Hugging Face organization](https://huggingface.co/Omega-Factory).
