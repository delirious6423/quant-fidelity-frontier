---
license: mit
license_link: https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/10fbf86fed7ecee4a061f8b499a618f46001cac1/README.md
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: tensorwire
tags:
- tensorwire
- size-medium
- base-china
- ornith-1.5
- vision
- code
- agent
- int5k32
---

# Ornith-1.5-35B-A3B, int5k32

This is [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B), quantized by Tensorwire to 5 bits. Ornith AI made the model.
We changed its number format and its file layout.

**These files need the Tensorwire engine.** They are a form for that engine alone, not a GGUF file for llama.cpp. The
`.safetensors` files open in any safetensors reader, but transformers and vLLM cannot load this layout as a model. For
those programs, use the original repository.

## What is here

| Files | Content |
|---|---|
| `L00000.safetensors` to `L00039.safetensors` | the 40 layers, one file for each layer |
| `skeleton.safetensors` | the tensors that belong to no layer, such as the embedding and the output head |
| `vision.safetensors` | the picture tower |
| `chat_template.jinja`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` | the maker's files, unchanged |
| `chain-freeze.json` | the format, the source and the shape of each tensor |
| `model.safetensors.index.json` | the file that holds each tensor |
| `MANIFEST.md5` | the md5 of each model file |

The whole set is 25.76 GB.

| Stored type | Tensors | GB |
|---|---|---|
| int5k32 | 31111 | 23.48 |
| F16 | 435 | 1.91 |
| F32 | 120 | under 0.01 |

## The format

- **int5k32:** each row of a weight matrix is cut into groups of 256 weights, and each group into 8 blocks of 32. Each weight is a 5-bit integer. Each block has a 6-bit scale and a 6-bit minimum, and each group has two FP16 factors for them. That is 5.5 bits a weight.
- This is the block structure of llama.cpp's Q5_K. The order of the bytes is our own.
- The linear layers, the experts, the router and the output head of the text model use this format.
- The embedding, the norms of the attention and MLP parts, and the picture tower are FP16. Four small tensors of each linear-attention layer are FP32.

## What we changed

- We quantized the linear layers, the experts, the router and the output head of the text model to int5k32.
- We cut the BF16 values of the FP16 tensors to FP16. Very small values lose bits in this step.
- The original holds all experts of a layer in two tensors. Here each expert has its own three tensors.
- We put the tensors into one file for each layer.
- We left out the draft layer of the original (`mtp.*`). `config.json` is the maker's file and still names it in `mtp_num_hidden_layers`.

Source: `ornith-ai/Ornith-1.5-35B-A3B` at revision `10fbf86fed7ecee4a061f8b499a618f46001cac1`.

## Limits

- The 5-bit weights are close to the original weights, but not equal. Answers can differ from those of the original.
- The maker's `preprocessor_config.json`, `processor_config.json` and `video_preprocessor_config.json` are not in this set. Our engine does not read them. It holds the same picture settings itself.
- The benchmark scores on the original card belong to the original weights in the maker's software, not to this form.
- The limits, risks and usage advice of the original model card also apply here.

## Check your copy

Run `md5sum -c MANIFEST.md5` in the main folder.

## Licence

MIT, the same as the original. The model repository names MIT, holds no licence file and names no copyright holder. Its card says that the Ornith family was developed on top of Qwen3.5 and Gemma4, and this model has the architecture of Qwen3.5. `LICENSE` holds the standard MIT text, and then a copy of the licence file of Qwen/Qwen3.5-35B-A3B, which is Apache-2.0. Tensorwire made the changes listed above. This is Tensorwire's work, and Ornith AI has not reviewed it.
