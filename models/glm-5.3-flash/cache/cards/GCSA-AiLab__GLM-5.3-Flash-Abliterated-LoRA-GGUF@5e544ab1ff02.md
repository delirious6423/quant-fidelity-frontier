---
license: mit
base_model:
- zai-org/GLM-5.3-Flash
tags:
- GLM
- UNCENSORED
- Abliterated
- LoRA
- GGUF
---

# GLM-5.3-Flash-Abliterated-LoRA-GGUF

## Base model and adapter / 基础模型与适配器

**zai-org/GLM-5.3-Flash**

Z.ai’s GLM-5.3-Flash is the first GLM-5 model trained natively on multiple modalities. It can interpret text, images and video to write code or plan a sequence of tool calls for an application. Pretraining used about 30 trillion multimodal tokens. Sparse and linear attention reduce the cost of long inputs. Three reasoning effort levels are available.

智谱 GLM-5.3-Flash 是 GLM-5 系列首款原生多模态模型，能结合图像、视频和文字理解需求，生成代码并为应用规划多步工具调用。它在预训练中使用约 30 万亿个多模态词元，结合稀疏注意力与线性注意力降低长文本处理开销，支持三档推理强度。

| Feature / 项目 | Upstream specifications / 原版规格 |
| --- | --- |
| Parameters and architecture / 参数与架构 | 320B total, 18B active per token. 45 layers. Each MoE layer uses 8 of 288 routed experts plus one shared expert<br>总量 320B，每词元激活 18B。45 层，每个混合专家层从 288 个路由专家中选 8 个，另有 1 个共享专家 |
| Context window / 上下文长度 | Up to 1,048,576 tokens in the original configuration<br>原模型配置上限为 1,048,576 个词元 |
| Input and output / 输入与输出 | Text, images and video → text<br>文本、图像、视频 → 文本 |
| Adapter parameters / 适配器参数 | PEFT LoRA · rank 1 · V1 143,927,296 · V2 138,618,880 |

These two rank-1 LoRAs let you compare how changes to GLM-5.3-Flash’s refusal behavior affect its answers. Keep the prompt and sampling settings fixed and check which details the base model, V1 and V2 preserve.

这两款秩为 1 的 LoRA 调整 GLM-5.3-Flash 的拒答行为。固定提示词和采样设置，比较基座、V1 和 V2 各自保留的关键信息。

This package contains only adapter weights. Supply a compatible base model separately. Context and inputs refer to the base model.

此仓仅含适配器，须另备兼容基座。表内的上下文和输入类型来自基座。

[Official model card](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Official configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Z.ai Docs](https://docs.z.ai/guides/vlm/glm-5.3-flash)

Unofficial community derivative of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), published by GCSA-AiLab.

这是 GCSA-AiLab 发布的 [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 非官方社区衍生版本。

LoRA adapters only; a compatible base model is required separately. V1 and V2 differ in the distribution of edited layers. Select a version after testing it against your evaluation goals.

仅包含 LoRA 适配器，须另备兼容的基础模型。V1 与 V2 的差异在于修改层的分布，请按评测目标验证后选择。

## Introduction and usage / 介绍与使用

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/en.md) | [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/zh-CN.md) | [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/zh-TW.md) | [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/ja.md) | [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/ko.md) | [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/fr.md) | [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/pt.md)

For sizes and exact file selections, open a language guide above. 各档下载量和文件选择见上方语言指南。

## Downloads / 下载

[`GLM-5.3-Flash-Ablitered-LoRA-v1.gguf`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/GLM-5.3-Flash-Ablitered-LoRA-v1.gguf) · [`GLM-5.3-Flash-Ablitered2-LoRA-v2.gguf`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/GLM-5.3-Flash-Ablitered2-LoRA-v2.gguf)

[Technical details · English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/technical-en.md) | [技术细节 · 简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF/blob/main/docs/technical-zh-CN.md)

Experimental changes to refusal behavior may alter safeguards. Validate outputs and safety measures before use; follow applicable laws and the [MIT](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE) upstream terms.

拒答相关行为的实验性调整可能改变安全保护。使用前请验证输出及安全措施，并遵守适用法律和上游许可证。
