---
base_model: Qwen/Qwen3.8-27B
language:
- multilingual
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- gguf
- qwen
- qwen3.8
- abliterix
- multimodal
- vision-language
- llama.cpp
- mtp
- speculative-decoding
library_name: gguf
---

# Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S/blob/main/docs/pt.md)

## Download

Choose one precision and run only its command. Each command saves a separate model folder. Sizes are in GiB.

| Precision | Model | With projector |
|---|---:|---:|
| `Q4_K_S` | 14.516 | 14.985 |

The command includes the matching vision projector (`mmproj`). Keep it with the model for image input.

### Q4_K_S

```bash
hf download GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S \
  Qwen3.8-27B-Q4_K_S.gguf \
  mmproj-Qwen3.8-27B-Q4_K_S.gguf \
  --local-dir ./Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S
```

Add `--dry-run` to preview the download. The size on disk excludes runtime memory. A successful download does not establish that oMLX or another backend can run this model.

## Runtime requirements

Use the projector supplied with this precision. Each precision has its own projector.

The optional MTP files are separate. If your runtime supports them, obtain the matching files from the original repository.

[Q4_K_S · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF/blob/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a/Q4_K_S/mtp-Qwen3.8-27B-BF16.gguf)

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Apache-2.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF/blob/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a/README.md) · [Source files · e738f3fd](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF/tree/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a) · [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [Apache-2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)
