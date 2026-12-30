---
base_model: zai-org/GLM-5.3-Flash
library_name: gguf
license: mit
pipeline_tag: image-text-to-text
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

# GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive

> **Public archive.** Choose one version below to avoid downloading the entire collection.
>
> **GGUF** [Q4 · 127.659 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q4) · [Q6 · 218.759 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q6) · [Q8_0 · 310.318 GiB](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Q8_0)

[English](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/en.md) · [简体中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/zh-CN.md) · [繁體中文](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/zh-TW.md) · [日本語](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/ja.md) · [한국어](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/ko.md) · [Français](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/fr.md) · [Português](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive/blob/main/docs/pt.md)

## Original model overview

Z.ai’s GLM-5.3-Flash is the first GLM-5 model trained natively on multiple modalities. It can interpret text, images and video to write code or plan a sequence of tool calls for an application. Pretraining used about 30 trillion multimodal tokens. Sparse and linear attention reduce the cost of long inputs. Three reasoning effort levels are available.

| Feature | Specifications |
| --- | --- |
| Source | zai-org/GLM-5.3-Flash |
| Parameters and architecture | 320B total, 18B active per token. 45 layers. Each MoE layer uses 8 of 288 routed experts plus one shared expert |
| Context window | Up to 1,048,576 tokens in the original configuration |
| Input and output | Text, images and video → text |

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

Choose one precision and run only its command. Each command saves a separate model folder. Sizes are in GiB.

| Precision | Model |
|---|---:|
| `Q4` | 127.659 |
| `Q6` | 218.759 |
| `Q8_0` | 310.318 |

### Q4

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive \
  GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive-Q4
```

### Q6

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive \
  GLM-5.3-Flash-Uncensored-GSQ-RCO-Q6.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive-Q6
```

### Q8_0

```bash
hf download GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive \
  GLM-5.3-Flash-Uncensored-Q8_0.gguf \
  --local-dir ./GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Archive-Q8_0
```

Add `--dry-run` to preview the files. Download sizes refer to disk space. Memory use depends on the runtime and context length.

## Runtime requirements

This GLM5-Next model already includes the merged LoRA v2. Do not apply the adapter a second time.

## Sources and terms

This is an unofficial community derivative published by GCSA-AiLab. It is intended for model-behavior research, authorized evaluation, and compatible deployment experiments. It is not an official release from the base-model provider.

This model includes experimental adjustments to refusal-related behavior that may alter the base model’s safeguards. Before use, validate its outputs and the necessary safety measures in the intended environment, and comply with applicable laws and the upstream license. Do not use it for unlawful activity or to harm others. Outputs may be inaccurate; reduced refusal does not establish better accuracy or unchanged capabilities. Files are provided AS IS, subject to the applicable license.

Applicable upstream license: **MIT**. Read the linked original terms and retain the required copyright notices and attribution when redistributing. This introduction does not amend the license. Inference software and other dependencies have their own terms.

[Original guide](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/blob/75437aaecab292d8cd08d1538848d99cde1eb6a5/README.md) · [Source files · 75437aae](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF-Original-Archive/tree/75437aaecab292d8cd08d1538848d99cde1eb6a5) · [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · [MIT](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE)

## Usage Warnings

- **Risk of Sensitive or Controversial Outputs**: This model’s safety filtering has been significantly reduced, potentially generating sensitive, controversial, or inappropriate content. Users should exercise caution and rigorously review generated outputs.
- **Not Suitable for All Audiences**: Due to limited content filtering, the model’s outputs may be inappropriate for public settings, underage users, or applications requiring high security.
- **Legal and Ethical Responsibilities**: Users must ensure their usage complies with local laws and ethical standards. Generated content may carry legal or ethical risks, and users are solely responsible for any consequences.
- **Research and Experimental Use**: It is recommended to use this model for research, testing, or controlled environments, avoiding direct use in production or public-facing commercial applications.
- **Monitoring and Review Recommendations**: Users are strongly advised to monitor model outputs in real-time and conduct manual reviews when necessary to prevent the dissemination of inappropriate content.
- **No Default Safety Guarantees**: Unlike standard models, this model has not undergone rigorous safety optimization. GCSA-AiLab bears no responsibility for any consequences arising from its use.
