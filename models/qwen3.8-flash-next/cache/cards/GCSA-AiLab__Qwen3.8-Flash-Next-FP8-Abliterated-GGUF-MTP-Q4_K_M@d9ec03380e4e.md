---
base_model:
- Qwen/Qwen3.8-Flash-Next
language:
- multilingual
license: other
license_name: qwen-community-license-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
tags:
- qwen
- qwen3.8
- abliterix
- mtp
- speculative-decoding
- mtp-only
- q4_k_m
---

# Qwen3.8-Flash-Next-FP8-Abliterated · GGUF · MTP Q4_K_M

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M/blob/main/docs/pt.md)

**MTP weights only.** These files require a matching main model for speculative decoding. They cannot generate answers on their own. The specifications and historical checks below refer to the model family.

**Main model** · [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M)

**Files for this version** · 2.597 GiB

## Original model overview

Qwen3.8-Flash-Next is an experimental multimodal model that previews the architecture behind Qwen4. Its sparse attention selects relevant passages in small blocks to reduce the cost of processing long inputs. It can analyze code across documents, interpret charts and videos and request tool calls. Reasoning effort is adjustable.

| Feature | Specifications |
| --- | --- |
| Source | Qwen/Qwen3.8-Flash-Next-FP8 |
| Parameters and architecture | 48-layer mixture of experts. The 125B language backbone activates 6B parameters per token. Separate components add 51B for n-gram embeddings and 4B for multi-token prediction (MTP). |
| Context window | 262,144 tokens natively, up to 1,000,000 with YaRN |
| Input and output | Text, images, video → text, code or tool call requests |

These are upstream specifications. Supported inputs and usable context depend on the files, runtime and memory.

[Official model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) · [Official configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/main/config.json)

## Available checks and test coverage

| Item | Historical results |
| --- | --- |
| Coverage | GGUF and MLX versions of Qwen3.8-Flash-Next modified with Abliterix |
| Refusals | The documentation describes how refusal behavior was adjusted. It reports no comparable refusal rates or general capability scores for these versions. |
| Other findings and limits | The technical notes list quantization settings, weights and MTP sidecar files. Official benchmark scores apply only to the unmodified model. |

[Source record · GGUF](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/technical-en.md#files) · [Source record · MLX](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-MLX-Archive/blob/main/docs/technical-en.md#mlx-quantization)

## Download

`mtp-Qwen3.8-Flash-Next-Abliterix-Direct-Q4_K_M.gguf`

Use the GGUF file as a separate MTP component in a runtime that supports `qwen4exp`. Keep the main weights and any vision projector in their original locations.

```bash
hf download GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M --local-dir ./Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M
```

Append `--dry-run` to preview the files. The size above covers model files and dependencies on disk. Memory use depends on the runtime and context length.

## Source files and license

[Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive · `6cff0bb63`](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/6cff0bb63ce7d0721d7597e2cd8d055da781ae04/Q4_KM) · [qwen-community-license-1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
