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
- int5k32
---

# Qwen3.8-27B, int5k32

This is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized by Tensorwire to 5 bits. Qwen made the model.
We changed its number format and its file layout.

**These files need the Tensorwire engine.** They are a form for that engine alone, not a GGUF file for llama.cpp. The
`.safetensors` files open in any safetensors reader, but transformers and vLLM cannot load this layout as a model. For
those programs, use the original repository.

Tensorwire 1.0.3 and earlier do not load this set. A later version will.

## What is here

| Files | Content |
|---|---|
| `L00000.safetensors` to `L00063.safetensors` | the 64 layers, one file for each layer |
| `skeleton.safetensors` | the tensors that belong to no layer, such as the embedding and the output head |
| `vision.safetensors` | the picture tower |
| `mtp-draft-head/` | the maker's own draft layer (MTP) in the same format, with its own copy of the embedding and the output head. The engine uses it to propose tokens |
| `chat_template.jinja`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` | the maker's files, unchanged |
| `chain-freeze.json` | the format, the source and the shape of each tensor |
| `model.safetensors.index.json` | the file that holds each tensor |
| `MANIFEST.md5` | the md5 of each model file |

The whole set is 25.38 GB.

| Stored type | Tensors | GB |
|---|---|---|
| int5k32 | 506 | 18.78 |
| F16 | 503 | 6.01 |
| F32 | 192 | 0.01 |

## The format

- **int5k32:** each row of a weight matrix is cut into groups of 256 weights, and each group into 8 blocks of 32. Each weight is a 5-bit integer. Each block has a 6-bit scale and a 6-bit minimum, and each group has two FP16 factors for them. That is 5.5 bits a weight.
- This is the block structure of llama.cpp's Q5_K. The order of the bytes is our own.
- The linear layers and the output head of the text model use this format.
- The embedding, the norms of the attention and MLP parts, and the picture tower are FP16. Four small tensors of each linear-attention layer are FP32.

## What we changed

- We quantized the linear layers and the output head of the text model to int5k32.
- We cut the BF16 values of the FP16 tensors to FP16. Very small values lose bits in this step.
- We put the tensors into one file for each layer, and the draft layer into its own folder.

Source: `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

## Limits

- The 5-bit weights are close to the original weights, but not equal. Answers can differ from those of the original.
- The maker's `preprocessor_config.json` and `video_preprocessor_config.json` are not in this set. Our engine does not read them. It holds the same picture settings itself.
- The benchmark scores on the original card belong to the original weights in the maker's software, not to this form.
- The limits, risks and usage advice of the original model card also apply here.

## Check your copy

Run `md5sum -c MANIFEST.md5` in the main folder, and in `mtp-draft-head`.

## Licence

Apache-2.0, the same as the original. `LICENSE` is the maker's own file, with the copyright line of Alibaba Cloud. Tensorwire made the changes listed above. This is Tensorwire's work, and Qwen has not reviewed it.
