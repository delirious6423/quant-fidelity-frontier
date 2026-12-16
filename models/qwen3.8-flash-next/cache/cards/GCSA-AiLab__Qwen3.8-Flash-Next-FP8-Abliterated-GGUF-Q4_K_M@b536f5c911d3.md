---
base_model:
- Qwen/Qwen3.8-Flash-Next
language:
- multilingual
library_name: llama.cpp
license: other
license_name: qwen-community-license-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
pipeline_tag: image-text-to-text
tags:
- gguf
- q4_k_m
- qwen
- qwen3.8
- abliterix
- quantized
- mtp
- speculative-decoding
- multimodal
- vision-language
- llama.cpp
---

# Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/docs/pt.md)

## Original model overview

Qwen3.8-Flash-Next is an experimental multimodal model that previews the architecture behind Qwen4. Its sparse attention selects relevant passages in small blocks to reduce the cost of processing long inputs. It can analyze code across documents, interpret charts and videos and request tool calls. Reasoning effort is adjustable.

| Feature | Specifications |
| --- | --- |
| Source | Qwen/Qwen3.8-Flash-Next-FP8 |
| Parameters and architecture | 48-layer mixture of experts. The 125B language backbone activates 6B parameters per token. Separate components add 51B for n-gram embeddings and 4B for multi-token prediction (MTP). |
| Context window | 262,144 tokens natively, up to 1,000,000 with YaRN |
| Input and output | Text, images, video → text, code or tool call requests |

[Official model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) · [Official configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/main/config.json)

## Available checks and test coverage

| Item | Historical results |
| --- | --- |
| Coverage | GGUF and MLX versions of Qwen3.8-Flash-Next modified with Abliterix |
| Refusals | The documentation describes how refusal behavior was adjusted. It reports no comparable refusal rates or general capability scores for these versions. |
| Other findings and limits | The technical notes list quantization settings, weights and MTP sidecar files. Official benchmark scores apply only to the unmodified model. |

[Source record · GGUF](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/technical-en.md#files) · [Source record · MLX](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-MLX-Archive/blob/main/docs/technical-en.md#mlx-quantization)

**Example prompt**

> Compare both versions of the API docs with these three clients. For each call site, list deprecated parameters, their replacements and the tests to add.

**Usage note** FP8 describes the source checkpoint. Check the precision of your chosen variant. The current GGUF release has no separate vision projector, so start with text and code.

## Download

This repository contains a single GGUF variant, **Q4_K_M**. The files below total about **110.946 GiB**.

- Model · [`Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf`](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M/blob/main/Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf)

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M
```

Add `--dry-run` to preview the files. Download sizes refer to disk space. Memory use depends on the runtime and context length.

## Runtime requirements

Use a build that supports `qwen4exp`. This export contains no separate image projector. MTP requires `draft-mtp` support.

**Optional MTP** · [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M)

Source files · [Q4_K_M · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/3deccfdd8df37f1f1894cb9861286a1a06706124/Q4_KM/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf)

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Qwen Community License 1.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/3deccfdd8df37f1f1894cb9861286a1a06706124/README.md) · [Source files · 3deccfdd](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/3deccfdd8df37f1f1894cb9861286a1a06706124) · [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
