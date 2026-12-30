---
base_model: zai-org/GLM-5.3-Flash
pipeline_tag: image-text-to-text
library_name: gguf
license: mit
tags:
- gsq
- rco
- lora-merged
- abliteration
- uncensored
- Q8
- Q6
- Q4
- model-collection
---

# GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive

> **Public archive.** Choose one version below to avoid downloading the entire collection.
>
> **GGUF** [Q4 · 127.659 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q4) · [Q6 · 218.759 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q6) · [Q8_0 · 310.318 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q8_0)
>
> **公开归档。** 请从下方选择一个独立版本，避免下载整个合集。

## Original model overview / 原版模型简介

**zai-org/GLM-5.3-Flash**

Z.ai’s GLM-5.3-Flash is the first GLM-5 model trained natively on multiple modalities. It can interpret text, images and video to write code or plan a sequence of tool calls for an application. Pretraining used about 30 trillion multimodal tokens. Sparse and linear attention reduce the cost of long inputs. Three reasoning effort levels are available.

智谱 GLM-5.3-Flash 是 GLM-5 系列首款原生多模态模型，能结合图像、视频和文字理解需求，生成代码并为应用规划多步工具调用。它在预训练中使用约 30 万亿个多模态词元，结合稀疏注意力与线性注意力降低长文本处理开销，支持三档推理强度。

| Feature / 项目 | Upstream specifications / 原版规格 |
| --- | --- |
| Parameters and architecture / 参数与架构 | 320B total, 18B active per token. 45 layers. Each MoE layer uses 8 of 288 routed experts plus one shared expert<br>总量 320B，每词元激活 18B。45 层，每个混合专家层从 288 个路由专家中选 8 个，另有 1 个共享专家 |
| Context window / 上下文长度 | Up to 1,048,576 tokens in the original configuration<br>原模型配置上限为 1,048,576 个词元 |
| Input and output / 输入与输出 | Text, images and video → text<br>文本、图像、视频 → 文本 |

This GGUF has no separate vision projector. Use it for text and code.

此 GGUF 未附独立视觉投影，建议用于文本和代码。

[Official model card](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Official configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Z.ai Docs](https://docs.z.ai/guides/vlm/glm-5.3-flash)

Unofficial community derivative of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), published by GCSA-AiLab.

这是 GCSA-AiLab 发布的 [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 非官方社区衍生版本。

Complete model with LoRA v2 already merged. Do not apply the original adapter again.

已合并 LoRA v2 的完整模型。请勿再次加载原始适配器。

## Introduction and usage / 介绍与使用

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/en.md) | [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/zh-CN.md) | [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/zh-TW.md) | [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/ja.md) | [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/ko.md) | [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/fr.md) | [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/pt.md)

For sizes and exact file selections, open a language guide above. 各档下载量和文件选择见上方语言指南。

## Downloads / 下载

[`Q4`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/tree/main/Q4) ·[`Q6`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/tree/main/Q6) · [`Q8`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/tree/main/Q8)

[Technical details · English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/technical-en.md) | [技术细节 · 简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/main/docs/technical-zh-CN.md)

Experimental changes to refusal behavior may alter safeguards. Validate outputs and safety measures before use; follow applicable laws and the [MIT](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE) upstream terms.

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

[Earlier multi-precision collection / 旧版多精度合集](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive)
