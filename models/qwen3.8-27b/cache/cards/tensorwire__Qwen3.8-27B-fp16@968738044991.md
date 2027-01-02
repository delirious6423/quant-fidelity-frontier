---
license: apache-2.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: tensorwire
tags:
- tensorwire
- size-medium
- maker-china
- base-china
- qwen3.8
- vision
- fp16
---

# Qwen3.8-27B, FP16

This is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized by Tensorwire to FP16, from the BF16 of the original. Qwen made the model.
We changed its number format and its file layout.

**These files need the Tensorwire engine.** They are a form for that engine alone, not a GGUF file for llama.cpp. The
`.safetensors` files open in any safetensors reader, but transformers and vLLM cannot load this layout as a model. For
those programs, use the original repository.

No released version of Tensorwire downloads this set yet.

## What is here

| Files | Content |
|---|---|
| `L00000.safetensors` to `L00063.safetensors` | the 64 layers, one file for each layer |
| `skeleton.safetensors` | the tensors that belong to no layer, such as the embedding and the output head |
| `vision.safetensors` | the picture tower |
| `chat_template.jinja`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` | the maker's files, unchanged |
| `chain-freeze.json` | the format, the source and the shape of each tensor |
| `model.safetensors.index.json` | the file that holds each tensor |
| `MANIFEST.md5` | the md5 of each model file |

The whole set is 55.28 GB.

| Stored type | Tensors | GB |
|---|---|---|
| F16 | 992 | 54.71 |
| F32 | 192 | 0.01 |

## The format

- All matrices, the embedding, the output head, the norms of the attention and MLP parts, and the picture tower are FP16, 16 bits a weight.
- Four small tensors of each linear-attention layer are FP32.

## What we changed

- We cut the BF16 values of the original to FP16. Very small values lose bits in this step. Nothing is quantized to fewer than 16 bits.
- We left out the draft layer of the original (`mtp.*`). `config.json` is the maker's file and still names it in `mtp_num_hidden_layers`.
- We put the tensors into one file for each layer.

Source: `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

## Limits

- FP16 holds less range than BF16. Answers can differ a little from those of the original.
- The maker's `preprocessor_config.json` and `video_preprocessor_config.json` are not in this set. Our engine does not read them. It holds the same picture settings itself.
- The benchmark scores on the original card belong to the original weights in the maker's software, not to this form.
- The limits, risks and usage advice of the original model card also apply here.

## Check your copy

Run `md5sum -c MANIFEST.md5` in the main folder.

## Licence

Apache-2.0, the same as the original. `LICENSE` is the maker's own file, with the copyright line of Alibaba Cloud. Tensorwire made the changes listed above. This is Tensorwire's work, and Qwen has not reviewed it.
