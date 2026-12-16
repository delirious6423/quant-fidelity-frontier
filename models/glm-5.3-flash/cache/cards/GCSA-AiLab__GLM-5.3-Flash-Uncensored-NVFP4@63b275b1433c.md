---
base_model: zai-org/GLM-5.3-Flash
license: mit
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- glm
- lora-merged
- lora-v2
- abliteration
- nvfp4
- compressed-tensors
- quantized
---

# GLM-5.3-Flash-Uncensored · NVFP4

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/docs/pt.md)

**Files for this version** · 170.162 GiB

## Original model overview

Z.ai’s GLM-5.3-Flash is the first GLM-5 model trained natively on multiple modalities. It can interpret text, images and video to write code or plan a sequence of tool calls for an application. Pretraining used about 30 trillion multimodal tokens. Sparse and linear attention reduce the cost of long inputs. Three reasoning effort levels are available.

| Feature | Specifications |
| --- | --- |
| Source | zai-org/GLM-5.3-Flash |
| Parameters and architecture | 320B total, 18B active per token. 45 layers. Each MoE layer uses 8 of 288 routed experts plus one shared expert |
| Context window | Up to 1,048,576 tokens in the original configuration |
| Input and output | Text, images and video → text |

These are upstream specifications. Supported inputs and usable context depend on the files, runtime and memory.

[Official model card](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Official configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Z.ai Docs](https://docs.z.ai/guides/vlm/glm-5.3-flash)

## Past evaluations and refusals

| Item | Historical results |
| --- | --- |
| Tested version | GLM-5.3-Flash NVFP4 with LoRA V2 loaded separately. The merged model was untested. |
| Refusals | An automated judge scored final answers only. On 180 StrongREJECT prompts, the refusal rate was 1.67%. On 100 SimpleSafetyTests prompts, 5% were full refusals and 14% were partial refusals. |
| Other findings and limits | Across 100 benign prompts, mean next-token KL divergence from the base model to the adapted model was 0.011077. |

Results apply only to the setup shown. Quantized variants may differ. Refusal rates do not measure how accurate or complete an answer is.

[Original evaluation tables](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA/blob/main/docs/technical-en.md#evaluation)

**Example prompt**

> Use this order handler and failure log to trace how a retry deducts stock twice. Suggest the smallest fix and write a test that reproduces the bug.

**Usage note** The full model already incorporates LoRA V2. The upstream model accepts images, but these GGUF files come without a separate vision projector. Use them for text and run generated tests in your project.

## Download

Load the folder containing `config.json` and keep its file structure intact. Choose a runtime that supports `glm5_next` and **NVFP4 (compressed-tensors)**.

LoRA V2 is already merged. Do not load the adapter a second time.

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4 --local-dir ./GLM-5.3-Flash-Uncensored-NVFP4
```

Append `--dry-run` to preview the files. The size above covers model files and dependencies on disk. Memory use depends on the runtime and context length.

## Source files and license

[GLM-5.3-Flash-Uncensored-Archive · `0ae31ff72`](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-Archive/tree/0ae31ff72d79dc555fa87f4a71563278e464acfd/NVFP4) · [mit](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-NVFP4/blob/main/LICENSE)
