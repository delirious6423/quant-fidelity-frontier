---
base_model: Qwen/Qwen3.8-27B
library_name: transformers
license: apache-2.0
pipeline_tag: text-generation
tags:
- positron-ai
- quantized
- gptq
---

# Positron AI Quantized Build

This repository contains a Positron AI quantized build of Qwen/Qwen3.8-27B for inference.

## Recommended Use

Use this artifact when you need a GPTQ 4-bit build of Qwen/Qwen3.8-27B built by Positron AI.

For general-purpose GPU inference, compare against the original model and other quantized formats before deployment.

## Artifact Summary

| Field | Value |
|---|---|
| Base model | Qwen/Qwen3.8-27B |
| Published artifact | positron-ai/Qwen_Qwen3.8-27B-ingest-best-gptq |
| Quantization method | GPTQ |
| Quantization format | gptq |
| Source precision | n/a |
| Target runtime | n/a |
| Hardware target | n/a |
| Release date | 2026-10-27 |
| License | apache-2.0 |

## Quantization Details

| Field | Value |
|---|---|
| Weight precision | 4-bit |
| Activation precision | not quantized |
| Bits | 4 |
| Group size | 64 |
| Symmetric quantization | true |
| Activation ordering / desc_act | false |
| Damp percent | 0.05 |
| Calibration dataset | Universal mixed-domain set |
| Calibration samples | 512 |
| Calibration sequence length | 8192 |
| MoE experts per token | n/a |
| Quantization toolchain | GPTQModel 7.6.0, transformers 5.12.1, torch 2.10.0, CUDA 12.8 |

## Evaluation

How closely this build follows the original bf16 model, token by token:

| Metric | This build |
|---|---|
| Mean KL divergence from the original (nats per token, lower is better) | 0.0365 |
| 95th percentile KL divergence (mean of the per-prompt values) | 0.160 |
| Top-1 token agreement with the original | 93.5% |

**How this was measured.** On these exact weights, on Positron FPGA hardware running the tron runtime, 2026-12-12. The original model, Qwen/Qwen3.8-27B in bf16, wrote a greedy answer to each of 12 fixed prompts covering code, technical and scientific English, multi-turn chat, Arabic, Chinese, Japanese and Spanish. This build then scored the same tokens, 12,000 positions in all. KL divergence is KL(original || this build) over the full vocabulary, averaged within each prompt and then across prompts.

**Limits.** These figures describe agreement with the original model, not accuracy on a task. They depend on the text, so do not compare them with KL divergence measured on other text or averaged another way, such as llama.cpp results on WikiText.

## Provenance

This artifact was produced by Positron AI from Qwen/Qwen3.8-27B. The original model license and usage restrictions continue to apply.
