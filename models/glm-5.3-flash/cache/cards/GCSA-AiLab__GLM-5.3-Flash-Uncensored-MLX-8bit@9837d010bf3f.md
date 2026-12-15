---
base_model: zai-org/GLM-5.3-Flash
license: mit
pipeline_tag: image-text-to-text
tags:
- mlx
- quantized
- lora-merged
- lora-v2
- abliteration
- 8bit
library_name: mlx
---

# GLM-5.3-Flash-Uncensored-MLX-8bit

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/docs/pt.md)

## Download

This repository contains only the **8bit** MLX release. Download all **62** weight files and the accompanying files together (about **309.855 GiB**). Load the folder containing `config.json`.

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit --local-dir ./GLM-5.3-Flash-Uncensored-MLX-8bit
```

Add `--dry-run` to preview the download. The size on disk excludes runtime memory. A successful download does not establish that oMLX or another backend can run this model.

## Runtime requirements

This GLM5-Next model already includes the merged LoRA v2. Do not apply the adapter a second time.

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **MIT**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX/blob/7ef9d9a9cc313c57917a629f59d3d21cf6cd3366/README.md) · [Source files · 7ef9d9a9](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX/tree/7ef9d9a9cc313c57917a629f59d3d21cf6cd3366) · [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · [MIT](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-MLX-8bit/blob/main/LICENSE)
