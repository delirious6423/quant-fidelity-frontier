---
library_name: transformers
pipeline_tag: image-text-to-text
license: apache-2.0
language:
- en
base_model:
- Qwen/Qwen3.8-27B
tags:
- mtp
- text-generation-inference
- llama-cpp
- llama-cli
- heretic
- uncensored
- decensored
- abliterated
- speculative-decoding
---

# **Qwen3.8-27B-abliterated-IQ-GGUF**

> **Qwen3.8-27B-abliterated-GGUF** is a GGUF-quantized conversion of huihui-ai/Huihui-Qwen3.8-27B-abliterated, an uncensored variant of Qwen/Qwen3.8-27B created via abliteration—an activation-editing technique that removes refusal behavior directly from model weights without TransformerLens. Built on the Qwen3.5 architecture, the underlying 27B dense model features a 64-layer hybrid design (Gated DeltaNet and Gated Attention), a native vision encoder for image/video understanding, a 262k context window (extensible to 1M via YaRN), and adjustable `reasoning_effort`, scoring 61.7 on SWE-bench Pro, 84.3 on OSWorld-Verified, and 89.2 on GPQA Diamond. Packaged across standard quantizations for local deployment via llama.cpp and compatible runtimes, **this GGUF format drops the Multi-Token Prediction (MTP) heads**, running strictly as a standard single-token autoregressive decoder without MTP speculative decoding benefits.

> [!NOTE]
> MTP — Speculative Decoding: Yes

> [!NOTE]
> Multi-Token Prediction (MTP) GGUF is a specialized GGUF model file format extension that integrates speculative decoding directly into the model weights to significantly accelerate local inference.  Unlike traditional speculative decoding which requires a separate, smaller "draft" model, MTP GGUF files include additional output heads within the main model architecture that predict multiple future tokens in a single forward pass.

## Model Files

| File Name | Quant Type | File Size | File Link | Description |
|-----------|------------|-----------|-----------|-------------|
| Qwen3.8-27B-abliterated.IQ4_NL.gguf | IQ4_NL | 16 GB | [Link](https://huggingface.co/prithivMLmods/Qwen3.8-27B-abliterated-IQ-GGUF/blob/main/Qwen3.8-27B-abliterated.IQ4_NL.gguf) | 4-bit Importance Quant (Non-Linear). High quality, often outperforming standard Q4_K_M at similar sizes, *recommended*. |
| Qwen3.8-27B-abliterated.IQ4_XS.gguf | IQ4_XS | 15.3 GB | [Link](https://huggingface.co/prithivMLmods/Qwen3.8-27B-abliterated-IQ-GGUF/blob/main/Qwen3.8-27B-abliterated.IQ4_XS.gguf) | 4-bit Importance Quant (Extra Small). Excellent balance of extreme compression and retained quality, *recommended*. |
| Qwen3.8-27B-abliterated.mmproj-bf16.gguf | mmproj-bf16 | 931 MB | [Link](https://huggingface.co/prithivMLmods/Qwen3.8-27B-abliterated-IQ-GGUF/blob/main/Qwen3.8-27B-abliterated.mmproj-bf16.gguf) | Multimodal projection file in BF16 format. Used for vision/image/video capabilities. |

## llama.cpp

LLM inference in C/C++ — https://github.com/ggml-org/llama.cpp

Quantized using llama.cpp by [prithivMLmods](https://huggingface.co/prithivMLmods).