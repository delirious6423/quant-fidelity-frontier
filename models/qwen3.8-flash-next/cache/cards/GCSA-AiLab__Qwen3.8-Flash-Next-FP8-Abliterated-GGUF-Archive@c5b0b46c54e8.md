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
- qwen
- qwen3.8
- abliterix
- quantized
- mtp
- speculative-decoding
- multimodal
- vision-language
- llama.cpp
- model-collection
---

# Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive

> **Public archive.** Choose one version below to avoid downloading the entire collection. If your runtime supports MTP, match its precision to the main model.
>
> **GGUF** [Q4_K_M · 110.946 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M) · [Q6_K · 156.105 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q6_K) · [Q8_0 · 175.281 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q8_0)
>
> **Optional MTP** [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M) · [Q6_K](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q6_K) · [Q8_0](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q8_0)

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive/blob/main/docs/pt.md)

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

Choose one precision and run only its command. Each command saves a separate model folder. Sizes are in GiB.

| Precision | Model |
|---|---:|
| `Q4_K_M` | 110.946 |
| `Q6_K` | 156.105 |
| `Q8_0` | 175.281 |

### Q4_K_M

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive-Q4_K_M
```

### Q6_K

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q6_K.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive-Q6_K
```

### Q8_0

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive \
  Qwen3.8-Flash-Next-Abliterix-Direct-Q8_0.gguf \
  --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive-Q8_0
```

Add `--dry-run` to preview the files. Download sizes refer to disk space. Memory use depends on the runtime and context length.

## Runtime requirements

Use a build that supports `qwen4exp`. This export contains no separate image projector. MTP requires `draft-mtp` support.

**Optional MTP** · [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M) · [Q6_K](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q6_K) · [Q8_0](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q8_0)

Source files · [Q4_K_M · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q4_KM/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf) · [Q6_K · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q6_K/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q6_K.gguf) · [Q8_0 · MTP](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/Q8/mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q8_0.gguf)

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **Qwen Community License 1.0**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8/README.md) · [Source files · 881b6c50](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/881b6c5027fc5a1b2ca94aaf63f77187b710e2d8) · [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
