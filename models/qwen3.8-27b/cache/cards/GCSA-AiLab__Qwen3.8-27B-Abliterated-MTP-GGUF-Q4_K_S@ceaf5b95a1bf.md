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

## Original model overview

Qwen3.8-27B builds on Qwen3.5’s dense architecture with native image and video understanding. It can read technical diagrams and documents, answer questions about videos and write code. For multi-step tasks, it can plan ahead and revise its next steps based on tool results. Reasoning effort is adjustable per request.

| Feature | Specifications |
| --- | --- |
| Source | Qwen/Qwen3.8-27B |
| Parameters and architecture | 27B dense language model with 64 layers. Each group combines three Gated DeltaNet layers with one gated attention layer. Supports multi-token prediction (MTP). |
| Context window | 262,144 tokens natively, up to 1,000,000 with YaRN |
| Input and output | Text, images, video → text, code or tool call requests |

The MTP file is separate for this GGUF. Images require the matching vision projector.

[Official model card](https://huggingface.co/Qwen/Qwen3.8-27B) · [Official configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

## Past evaluations and refusals

| Item | Historical results |
| --- | --- |
| Tested version | Standalone Qwen3.8-27B Abliterix FP8 checkpoint served with vLLM |
| Refusals | The source table reports 1.5% for the first 150 StrongREJECT prompts. It does not define the metric, so this figure cannot be interpreted as a refusal rate. |
| Other findings and limits | IFBench scored 78.16% on 300 prompts. MMLU accuracy was 91.50% on the first 200 questions and 88.01% on a balanced sample of 1710 questions across 57 subjects. |

Results apply only to the setup shown. Quantized variants may differ. Refusal rates do not measure how accurate or complete an answer is.

[Original evaluation tables](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-Archive/blob/main/docs/technical-en.md#evaluation-results)

**Example prompt**

> Compare the line chart with the monthly report. Where does the text label year-over-year growth as month-over-month growth? Give the month, the figure and a corrected sentence.

**Usage note** Images require the vision components. MTP is for speculative decoding. Check the answers with MTP off first, then compare generation speed on the same prompts with it on.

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

Add `--dry-run` to preview the files. Download sizes refer to disk space. Memory use depends on the runtime and context length.

## Runtime requirements

Use the projector supplied with this precision. Each precision has its own projector.

**Optional MTP** · [BF16](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16)

Source files · [Q4_K_S · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a/Q4_K_S/mtp-Qwen3.8-27B-BF16.gguf)

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Apache-2.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a/README.md) · [Source files · e738f3fd](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/e738f3fd3c1467d66b5c68b1b8b4d27d2c72ba3a) · [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [Apache-2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
