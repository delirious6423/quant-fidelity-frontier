---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
repo_description: "Compressed Dense Turbo GGUF Q4_K_M / Q8_0 / Q2_K + BF16 mmproj weights for Qwen/Qwen3.8-27B (24.4B pruned from 27.3B; 262,144 native context)."
tags:
  - gguf
  - dense
  - compressed
  - quantized
  - qwen3_5
  - multimodal
  - llama-cpp
  - omega-factory
  - qwen3.8
  - qwen
language:
  - en
---

# Qwen3.8-27B-Turbo (GGUF)

[![Omega Factory Verified](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1) [![Release Report](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f172a?style=flat)](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-apache--2.0-16a34a?style=flat)](https://www.apache.org/licenses/LICENSE-2.0)

- **Footprint:** 54.66 GB → **18.03 GB** (67.0% smaller). (`Q8_0`, `Q4_K_M`, and `Q2_K` GGUF rungs included)
- **Base & Modalities:** Compressed build of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (rev `37561816e66b`) · Text + Vision (companion `mmproj-BF16` included)
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and item-level McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1).

> Supersedes [Omega-Factory/Qwen3.8-27B-GGUF](https://huggingface.co/Omega-Factory/Qwen3.8-27B-GGUF). Supersedes the basic v1 quantization ladder by structurally pruning 2.94B feed-forward parameters and quantizing with imatrix calibration, resolving v1's -25.5 pp GSM8K drop at Q4_K_M while shipping the companion BF16 vision projector.

## Precision & Accuracy Matrix

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Status | SHA-256 |
|---|---:|---|---:|---:|---:|---|---|
| BF16 Base | 54.66 GB | 1.00x | 96.00% (+0.00 pp) | 86.00% (+0.00 pp) | 53.00% (+0.00 pp) | Baseline Ground Truth | — |
| Q8_0 | 25.92 GB | 0.47x (-53%) | 93.00% (-3.00 pp) | 82.50% (-3.50 pp) | 54.00% (+1.00 pp) | Near-Lossless | ca1b1fb31317f7746ebf312c3158b783145e4a4179ddcd541a7720593d80cc78 |
| Q4_K_M (recommended) | 18.03 GB | 0.33x (-67%) | 95.50% (-0.50 pp) | 83.50% (-2.50 pp) | 49.50% (-3.50 pp) | Recommended | 519766ba408ef539e003e4db8d90983db13f31b08209115c37c07cb94e66ef63 |
| Q2_K | 14.34 GB | 0.26x (-74%) | 93.50% (-2.50 pp) | 87.00% (+1.00 pp) | 43.50% (-9.50 pp) | Constrained Edge | 6cdd40ea4dc80a148f95fcfe371d77be0967c53965668194d111873de1e075f1 |

### Hardware & VRAM Guide

| Quant Level | Est. Disk Size | Target VRAM (Inference) | Recommended GPU Class |
|:---|---:|---:|:---|
| **GGUF Q4_K_M** (this build) | **~18.03 GB** | **~20.00 GB** | **20-24 GB reference band** |
| Base Model (GGUF BF16) | ~54.66 GB | ~58.00 GB | 2x48 GB / 80 GB reference band |

Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

## Quickstart & How to Run

### `llama.cpp` (recommended — direct from Hugging Face)

```bash
# Interactive CLI (downloads Q4_K_M automatically)
llama-cli -hf Omega-Factory/Qwen3.8-27B-Turbo-GGUF:Q4_K_M -ngl 99

# OpenAI-compatible local API server
llama-server -hf Omega-Factory/Qwen3.8-27B-Turbo-GGUF:Q4_K_M -ngl 99 --port 8080
```

### Ollama

```bash
ollama run hf.co/Omega-Factory/Qwen3.8-27B-Turbo-GGUF
```

### Multimodal Vision (`llama-mtmd-cli`)

```bash
huggingface-cli download Omega-Factory/Qwen3.8-27B-Turbo-GGUF Qwen3.8-27B-Turbo-Q4_K_M.gguf Qwen3.8-27B-Turbo-mmproj-BF16.gguf --local-dir .
llama-mtmd-cli -m Qwen3.8-27B-Turbo-Q4_K_M.gguf --mmproj Qwen3.8-27B-Turbo-mmproj-BF16.gguf --image photo.png -p "Describe this image."
```

## Recommended Sampling Parameters

| Parameter | Value |
|---|---|
| Temperature (Greedy Eval) | 0.0 (deterministic benchmark protocol) |
| Temperature (Interactive Chat) | 0.6 - 0.7 with min_p 0.01 |
| Reasoning Controls | Chat template supports enable_thinking and reasoning_effort (xhigh, medium, low) |
| GPU Offload | -ngl 99 -fa on (profile peak VRAM for your context length) |

## Model Architecture Specifications

| Parameter | Value |
|---|---|
| Architecture | Dense Vision-Language Hybrid (Qwen3_5ForConditionalGeneration) |
| Parameters (Before -> After) | 27,320,697,856 -> 24,379,416,064 (-10.8%) |
| Text Layers | 64 (48 Gated DeltaNet linear attention + 16 full attention) |
| Native Context Length | 262,144 tokens |
| Vision Encoder | 27-layer multimodal vision projector (BF16 mmproj GGUF) |

## Chat Template

Embedded Qwen3.5 ChatML template with tool calling, vision tokens, and optional enable_thinking / reasoning_effort controls (xhigh default, medium, low).

## Paired Evaluation Details

**Not measured / not published:**

| capability | why no number is published |
|---|---|
| ARC-Challenge (MC) | sample too small to produce a resolved uncertainty statement |
| GSM8K | sample too small to produce a resolved uncertainty statement |
| MATH-500 | sample too small to produce a resolved uncertainty statement |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | ARC-MC | 186 | 192 | 200 | 8 | 2 | -3.00 pp |
| Q8_0 | GSM8K | 165 | 172 | 200 | 15 | 8 | -3.50 pp |
| Q8_0 | MATH-500 | 108 | 106 | 200 | 14 | 16 | +1.00 pp |
| Q4_K_M | ARC-MC | 191 | 192 | 200 | 3 | 2 | -0.50 pp |
| Q4_K_M | GSM8K | 167 | 172 | 200 | 15 | 10 | -2.50 pp |
| Q4_K_M | MATH-500 | 99 | 106 | 200 | 21 | 14 | -3.50 pp |
| Q2_K | ARC-MC | 187 | 192 | 200 | 7 | 2 | -2.50 pp |
| Q2_K | GSM8K | 174 | 172 | 200 | 12 | 14 | +1.00 pp |
| Q2_K | MATH-500 | 87 | 106 | 200 | 23 | 4 | -9.50 pp |

## How to Read These Benchmarks

Paired holdout evaluation (N=200 per category, 600 total prompts, seed 42) run via llama-server greedy chat completions against the uncompressed BF16 baseline.

- **Smaller footprint, not new capabilities:** Compression reduces disk and memory size; it does not add capability beyond the base BF16 weights. Small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over the base model.
- **What the 95% confidence interval means:** On a 200-item paired evaluation, a score difference whose 95% confidence interval crosses zero means the compressed build cannot be statistically separated from the BF16 baseline at this sample size—it does not prove the two models behave identically on every prompt.
- **Why we show McNemar flips (`Broke` / `Fixed`):** Overall accuracy can hide prompt-level churn. Showing how many individual questions flipped from right to wrong (`Broke`) vs. wrong to right (`Fixed`) lets you see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

Base model: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) · Base revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.

This build was produced by **structurally pruning feed-forward layers of** the base dense model and then quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Primary-build results were measured on `Qwen3.8-27B-Turbo-Q4_K_M.gguf`, sha256 `519766ba408ef539e003e4db8d90983db13f31b08209115c37c07cb94e66ef63`.
Exact artifact size: 18028549632 bytes.

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `Qwen3.8-27B-Turbo-Q4_K_M.gguf` | primary | GGUF Q4_K_M | 18,028,549,632 | `519766ba408ef539e003e4db8d90983db13f31b08209115c37c07cb94e66ef63` |
| `Qwen3.8-27B-Turbo-Q8_0.gguf` | quant_rung | GGUF Q8_0 | 25,921,889,792 | `ca1b1fb31317f7746ebf312c3158b783145e4a4179ddcd541a7720593d80cc78` |
| `Qwen3.8-27B-Turbo-Q2_K.gguf` | quant_rung | GGUF Q2_K | 14,340,367,872 | `6cdd40ea4dc80a148f95fcfe371d77be0967c53965668194d111873de1e075f1` |
| `Qwen3.8-27B-Turbo-mmproj-BF16.gguf` | mmproj | GGUF BF16 | 931,145,888 | `355817f1e18d1af0c9712f65e475f02c3b0457256f8d9ae300ca25ce6c222ab3` |

## License and Attribution

Base model license: apache-2.0.
- The base model license text is included in the repository `LICENSE` file.
- Upstream model weights are attributed to `Qwen/Qwen3.8-27B`; this repository publishes a compressed derivative.

## Scope & Limitations

No claim is made that lost capability can be recovered.

## Contact & Issue Reporting

Report issues via the [release page](https://omega-factory.ai/models/qwen3.8-27b-turbo-gguf-v1), [Omega Factory](https://omega-factory.ai), or the [Hugging Face organization](https://huggingface.co/Omega-Factory).
