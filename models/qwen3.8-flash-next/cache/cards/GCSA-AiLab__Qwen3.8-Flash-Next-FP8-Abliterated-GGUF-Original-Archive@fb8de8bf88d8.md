---
license: other
license_name: qwen-community-license-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
pipeline_tag: image-text-to-text
library_name: llama.cpp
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
language:
- multilingual
---

# Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive

> **Public archive.** Choose one version below to avoid downloading the entire collection. If your runtime supports MTP, match its precision to the main model.
>
> **GGUF** [Q4_K_M · 110.946 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q4_K_M) · [Q6_K · 156.105 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q6_K) · [Q8_0 · 175.281 GiB](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Q8_0)
>
> **Optional MTP** [Q4_K_M](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q4_K_M) · [Q6_K](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q6_K) · [Q8_0](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-MTP-Q8_0)
>
> **公开归档。** 请从下方选择一个独立版本，避免下载整个合集。如运行时支持 MTP，请选与主模型同精度的 MTP 文件。

## Original model overview / 原版模型简介

**Qwen/Qwen3.8-Flash-Next-FP8**

Qwen3.8-Flash-Next is an experimental multimodal model that previews the architecture behind Qwen4. Its sparse attention selects relevant passages in small blocks to reduce the cost of processing long inputs. It can analyze code across documents, interpret charts and videos and request tool calls. Reasoning effort is adjustable.

Qwen3.8-Flash-Next 是率先试用 Qwen4 架构的实验性多模态模型。它用稀疏注意力按小块筛选相关内容，降低处理长文本时的开销。模型能跨文档分析代码，理解图表与视频，也能根据任务调整推理深度并生成工具调用请求。

| Feature / 项目 | Upstream specifications / 原版规格 |
| --- | --- |
| Parameters and architecture / 参数与架构 | 48-layer mixture of experts. The 125B language backbone activates 6B parameters per token. Separate components add 51B for n-gram embeddings and 4B for multi-token prediction (MTP).<br>48 层混合专家模型，语言主干 125B，每词元激活 6B。另有 51B 的 n-gram 嵌入和 4B 的多词元预测模块（MTP）。 |
| Context window / 上下文长度 | 262,144 tokens natively, up to 1,000,000 with YaRN<br>原生 262,144 个词元，启用 YaRN 可扩至 1,000,000 个词元 |
| Input and output / 输入与输出 | Text, images, video → text, code or tool call requests<br>文本、图片、视频 → 文本、代码或工具调用请求 |

This GGUF has no separate vision projector. Use it for text and code.

此 GGUF 未附独立视觉投影，建议用于文本和代码。

[Official model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) · [Official configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/main/config.json)

Unofficial community derivative of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), published by GCSA-AiLab.

这是 GCSA-AiLab 发布的 [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 非官方社区衍生版本。

Multimodal Mixture-of-Experts derivative with optional MTP.

多模态混合专家衍生模型，可选 MTP。

## Introduction and usage / 介绍与使用

[English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/en.md) | [简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/zh-CN.md) | [繁體中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/zh-TW.md) | [日本語](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/ja.md) | [한국어](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/ko.md) | [Français](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/fr.md) | [Português](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/pt.md)

For sizes and exact file selections, open a language guide above. 各档下载量和文件选择见上方语言指南。

## Downloads / 下载

[`Q4_KM`](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/main/Q4_KM) · [`Q6_K`](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/main/Q6_K) · [`Q8`](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/tree/main/Q8)

[Technical details · English](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/technical-en.md) | [技术细节 · 简体中文](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Original-Archive/blob/main/docs/technical-zh-CN.md)

Experimental changes to refusal behavior may alter safeguards. Validate outputs and safety measures before use; follow applicable laws and the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) upstream terms.

拒答相关行为的实验性调整可能改变安全保护。使用前请验证输出及安全措施，并遵守适用法律和上游许可证。

## Usage Warnings / 使用警告

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.<br>
  **可能生成敏感或有争议的内容**　本模型的安全过滤能力已大幅降低，可能生成敏感、有争议或不当的内容。请谨慎使用，并严格审查生成结果。
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.<br>
  **并非适合所有人群和场景**　由于内容过滤有限，模型输出可能不适合在公共场合展示、向未成年人提供，或用于安全要求较高的应用。
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.<br>
  **法律与伦理责任**　用户必须确保使用方式符合当地法律和伦理规范。生成内容可能带来法律或伦理风险，相关后果由用户自行承担。
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.<br>
  **建议用于研究和实验**　建议将本模型用于研究和测试，或在受控环境中使用。请避免将其直接部署到生产环境或面向公众的商业应用中。
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.<br>
  **建议实时监控与人工复核**　强烈建议实时监控模型输出，并在必要时进行人工复核，防止不当内容传播。
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.<br>
  **默认不提供安全保障**　与标准模型不同，本模型未经严格的安全优化。GCSA-AiLab 对使用本模型产生的任何后果不承担责任。

[Earlier multi-precision collection / 旧版多精度合集](https://huggingface.co/GCSA-AiLab/Qwen3.8-Flash-Next-FP8-Abliterated-GGUF-Archive)
