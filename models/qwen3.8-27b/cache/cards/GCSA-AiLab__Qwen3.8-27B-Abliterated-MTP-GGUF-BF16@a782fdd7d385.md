---
base_model: Qwen/Qwen3.8-27B
language:
- multilingual
license: apache-2.0
tags:
- qwen
- qwen3.8
- abliterix
- mtp
- speculative-decoding
- mtp-only
- bf16
---

# Qwen3.8-27B-Abliterated · GGUF · MTP BF16

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16/blob/main/docs/pt.md)

**MTP weights only.** These files require a matching main model for speculative decoding. They cannot generate answers on their own. The specifications and historical checks below refer to the model family.

**Main model** · [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_M) · [Q4_K_S](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S) · [Q6_K](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q6_K) · [Q8_0](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q8_0)

**Files for this version** · 5.538 GiB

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

## Download

`mtp-Qwen3.8-27B-BF16.gguf`

Use the GGUF file as a separate MTP component in a runtime that supports Qwen3.8-27B. Keep the main weights and any vision projector in their original locations.

```bash
hf download GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16 --local-dir ./Qwen3.8-27B-Abliterated-MTP-GGUF-BF16
```

Append `--dry-run` to preview the files. The size above covers model files and dependencies on disk. Memory use depends on the runtime and context length.

## Source files and license

[Qwen3.8-27B-Abliterated-MTP-GGUF-Archive · `86f1ca337`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/86f1ca3371521647ce2515e9239586818b52c3eb/Q4_K_M) · [apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
