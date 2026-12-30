---
base_model: Qwen/Qwen3.8-27B
language:
- multilingual
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- qwen
- qwen3.8
- abliterix
- safetensors
- vllm
- mtp
- speculative-decoding
- multimodal
- vision-language
- int4
- compressed-tensors
- quantized
---

# Qwen3.8-27B-Abliterated-MTP · INT4

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4/blob/main/docs/pt.md)

**Files for this version** · 18.103 GiB

## Original model overview

Qwen3.8-27B builds on Qwen3.5’s dense architecture with native image and video understanding. It can read technical diagrams and documents, answer questions about videos and write code. For multi-step tasks, it can plan ahead and revise its next steps based on tool results. Reasoning effort is adjustable per request.

| Feature | Specifications |
| --- | --- |
| Source | Qwen/Qwen3.8-27B |
| Parameters and architecture | 27B dense language model with 64 layers. Each group combines three Gated DeltaNet layers with one gated attention layer. Supports multi-token prediction (MTP). |
| Context window | 262,144 tokens natively, up to 1,000,000 with YaRN |
| Input and output | Text, images, video → text, code or tool call requests |

These are upstream specifications. Supported inputs and usable context depend on the files, runtime and memory.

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

Load the folder containing `config.json` and keep its file structure intact. Choose a runtime that supports `qwen3_5` and **INT4 (compressed-tensors)**.

Keep `model-mtp-bf16.safetensors` with the other shards. The weight index references it even if speculative decoding is off.

```bash
hf download GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-INT4 --local-dir ./Qwen3.8-27B-Abliterated-MTP-INT4
```

Append `--dry-run` to preview the files. The size above covers model files and dependencies on disk. Memory use depends on the runtime and context length.

## Source files and license

[Qwen3.8-27B-Abliterated-MTP-Archive · `345bd5110`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-Archive/tree/345bd51107dd315930df1c350d3aae71830fe323/INT4) · [apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
