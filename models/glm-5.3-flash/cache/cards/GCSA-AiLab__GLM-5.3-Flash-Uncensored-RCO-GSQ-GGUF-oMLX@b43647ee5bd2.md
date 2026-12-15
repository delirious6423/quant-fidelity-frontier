---
base_model: zai-org/GLM-5.3-Flash
library_name: gguf
license: mit
pipeline_tag: image-text-to-text
tags:
- gguf
- gsq
- rco
- lora-merged
- abliteration
- uncensored
- Q8
- Q6
- Q4
---

# GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX/blob/main/docs/pt.md)

## Download

Choose one precision and run only its command. Each command saves a separate model folder. Sizes are in GiB.

| Precision | Model |
|---|---:|
| `Q4` | 127.659 |
| `Q6` | 218.759 |
| `Q8_0` | 310.318 |

### Q4

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX \
  GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX-Q4
```

### Q6

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX \
  GLM-5.3-Flash-Uncensored-GSQ-RCO-Q6.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX-Q6
```

### Q8_0

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX \
  GLM-5.3-Flash-Uncensored-Q8_0.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-oMLX-Q8_0
```

Add `--dry-run` to preview the download. The size on disk excludes runtime memory. A successful download does not establish that oMLX or another backend can run this model.

## Runtime requirements

This GLM5-Next model already includes the merged LoRA v2. Do not apply the adapter a second time.

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **MIT**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF/blob/75437aaecab292d8cd08d1538848d99cde1eb6a5/README.md) · [Source files · 75437aae](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF/tree/75437aaecab292d8cd08d1538848d99cde1eb6a5) · [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · [MIT](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE)
