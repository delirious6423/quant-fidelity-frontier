---
base_model: Qwen/Qwen3.8-27B
language:
- multilingual
library_name: mlx
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- mlx
- qwen
- qwen3.8
- mlx-vlm
- safetensors
- abliterix
- quantized
- multimodal
- vision-language
- mtp
- speculative-decoding
- 6bit
---

# Qwen3.8-27B-Abliterated-MTP-MLX-6bit

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit/blob/main/docs/pt.md)

## Download

This repository contains only the **6bit** MLX release. Download all **6** weight files and the accompanying files together (about **21.554 GiB**). Load the folder containing `config.json`.

```bash
hf download GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX-6bit --local-dir ./Qwen3.8-27B-Abliterated-MTP-MLX-6bit
```

Add `--dry-run` to preview the download. The size on disk excludes runtime memory. A successful download does not establish that oMLX or another backend can run this model.

## Runtime requirements

Keep the MTP weights referenced by the index even when speculative decoding is disabled. Use a build with Qwen3.8-27B support.

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Apache-2.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX/blob/b90572e345da612bc8aef503d838ef99c6c341fc/README.md) · [Source files · b90572e3](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-MLX/tree/b90572e345da612bc8aef503d838ef99c6c341fc) · [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [Apache-2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)
