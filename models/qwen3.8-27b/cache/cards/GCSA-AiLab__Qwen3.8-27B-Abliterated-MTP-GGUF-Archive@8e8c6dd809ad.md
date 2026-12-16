---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- qwen
- qwen3.8
- abliterix
- multimodal
- vision-language
- llama.cpp
- mtp
- speculative-decoding
- model-collection
language:
- multilingual
---

# Qwen3.8-27B-Abliterated-MTP-GGUF-Archive

> **Public archive.** Choose one version below to avoid downloading the entire collection. For image input, keep the matching `mmproj` file from the same GGUF repository. All versions share the same optional MTP file.
>
> **GGUF** [Q4_K_M · 15.897 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_M) · [Q4_K_S · 14.985 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q4_K_S) · [Q6_K · 21.142 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q6_K) · [Q8_0 · 27.218 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Q8_0)
>
> **Optional MTP** [BF16](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-BF16)
>
> **公开归档。** 请从下方选择一个独立版本，避免下载整个合集。如需图像输入，请保留所选 GGUF 仓的配套 `mmproj` 文件。各档共用同一份可选 MTP 文件。

## Original model overview / 原版模型简介

**Qwen/Qwen3.8-27B**

Qwen3.8-27B builds on Qwen3.5’s dense architecture with native image and video understanding. It can read technical diagrams and documents, answer questions about videos and write code. For multi-step tasks, it can plan ahead and revise its next steps based on tool results. Reasoning effort is adjustable per request.

Qwen3.8-27B 沿用 Qwen3.5 的稠密架构，原生支持图像和视频理解。它能读懂科技图表和文档，结合视频内容回答问题，也可编写代码、规划多步任务，并根据工具返回的信息调整后续步骤。每次请求都可单独控制推理深度。

| Feature / 项目 | Upstream specifications / 原版规格 |
| --- | --- |
| Parameters and architecture / 参数与架构 | 27B dense language model with 64 layers. Each group combines three Gated DeltaNet layers with one gated attention layer. Supports multi-token prediction (MTP).<br>27B 稠密语言模型，共 64 层。每组包含 3 层 Gated DeltaNet 和 1 层门控注意力，支持多词元预测（MTP）。 |
| Context window / 上下文长度 | 262,144 tokens natively, up to 1,000,000 with YaRN<br>原生 262,144 个词元，启用 YaRN 可扩至 1,000,000 个词元 |
| Input and output / 输入与输出 | Text, images, video → text, code or tool call requests<br>文本、图片、视频 → 文本、代码或工具调用请求 |

For images, load the matching vision projector with a runtime that supports this model.

本版处理图像需加载配套的视觉投影，并使用支持该模型的运行端。

[Official model card](https://huggingface.co/Qwen/Qwen3.8-27B) · [Official configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)

Unofficial community derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), published by GCSA-AiLab.

这是 GCSA-AiLab 发布的 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 非官方社区衍生版本。

Dense multimodal derivative with optional MTP.

稠密多模态衍生模型，可选 MTP。

## Introduction and usage / 介绍与使用

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/en.md) | [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/zh-CN.md) | [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/zh-TW.md) | [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/ja.md) | [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/ko.md) | [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/fr.md) | [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/pt.md)

For sizes and exact file selections, open a language guide above. 各档下载量和文件选择见上方语言指南。

## Downloads / 下载

[`Q4_K_M`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/main/Q4_K_M) · [`Q4_K_S`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/main/Q4_K_S) · [`Q6_K`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/main/Q6_K) · [`Q8_0`](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/tree/main/Q8_0)

[Technical details · English](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/technical-en.md) | [技术细节 · 简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-27B-Abliterated-MTP-GGUF-Archive/blob/main/docs/technical-zh-CN.md)

Experimental changes to refusal behavior may alter safeguards. Validate outputs and safety measures before use; follow applicable laws and the [Apache-2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE) upstream terms.

拒答相关行为的实验性调整可能改变安全保护。使用前请验证输出及安全措施，并遵守适用法律和上游许可证。
