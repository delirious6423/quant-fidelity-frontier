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

# Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX/blob/main/docs/pt.md)

## Download

Choose one precision and run only its command. Each command saves a separate model folder. Sizes are in GiB.

| Precision | Model |
|---|---:|
| `Q4_K_M` | 110.946 |
| `Q6_K` | 156.105 |
| `Q8_0` | 175.281 |

### Q4_K_M

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX-Q4_K_M
```

### Q6_K

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q6_K.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX-Q6_K
```

### Q8_0

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q8_0.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-oMLX-Q8_0
```

Add `--dry-run` to preview the download. The size on disk excludes runtime memory. A successful download does not establish that oMLX or another backend can run this model.

## Runtime requirements

Use a build that supports `qwen4exp`. This export contains no separate image projector. MTP requires `draft-mtp` support.

The optional MTP files are separate. If your runtime supports them, obtain the matching files from the original repository.

[Q4_K_M · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q4_KM/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf) · [Q6_K · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q6_K/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q6_K.gguf) · [Q8_0 · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q8/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q8_0.gguf)

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Qwen Community License 1.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/README.md) · [Source files · 881b6c50](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF/tree/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8) · [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
