---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- qwen
- qwen3
- qwen3.8
- multimodal
- vision-language
- gguf
- qlora
- educational
- text-generation
base_model: Qwen/Qwen3.8-27B
datasets:
- FLCgeigeigei/tinyvision-vlm-data
- sam-llm-dev/SAM-Family-Dataset
language:
- en
- zh
---
# Qwen3.8-27B-SAM (Small Assistant Model)

**Qwen3.8-27B-SAM** is a multimodal fine-tuned derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) engineered for fact-dense educational explanations, conceptual understanding and multimodal interaction.

## Overview & Purpose

- **Multimodal Capabilities:** Combines text and vision capabilities, allowing the model to process both written prompts and visual information.
- **Teaching Focus:** Fine-tuned to break down concepts clearly and concisely for students and educators.
- **27B Parameters:** Built on a larger model architecture to support more complex reasoning and richer responses.
- **GGUF Availability:** Distributed in Q4_K_M, Q8_0 and F16 quantisations for different hardware configurations.

## Training & Development

Qwen3.8-27B-SAM was developed using a staged fine-tuning pipeline. The process began with QLoRA fine-tuning on a dataset of 4,500 user-message examples, followed by the generation of 4,096 text embedding targets. The vision component was then trained using paired visual and text data, before visual-token caching and multimodal alignment were performed. This approach combines personalised text adaptation with vision training and alignment, while retaining the underlying Qwen3.8-27B architecture. The resulting model was exported into GGUF format, with separate language-model, vision-projector and text-adapter components.

## Known Limitations

- **Conceptual & Fact Explanations:** Designed to provide clear explanations and structured breakdowns of topics.
- **Standalone Mathematics:** Do not rely on this standalone checkpoint for unverified numerical calculations.
- **Multimodal Alignment:** The vision and alignment training pipeline uses a custom training approach and may not reproduce every capability of the original model's native multimodal processing.

## License & Attribution

This model is a modified derivative of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Copyright Alibaba Cloud) and is governed by the **Apache License 2.0** (included in `LICENSE`).

For research inquiries, collaboration, or feedback, open a thread in the Community tab or email: `samllmdev@gmail.com`.