---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
pipeline_tag: text-generation
tags:
  - gguf
  - shifter
  - quantized
---

# Qwen3.8-27B GGUF

Shifter GGUF files for [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). The first release is calibrated SQ8.

| Quant | File | Download size |
| --- | --- | ---: |
| SQ8 | [Qwen3.8-27B-SQ8.gguf](Qwen3.8-27B-SQ8.gguf) | 29.98 GB |

## Run with Shifter

Tested with Shifter 0.1.0 on Linux with an NVIDIA RTX 5090. This file uses Shifter GGUF tensor types and requires a compatible loader. Stock llama.cpp does not load this file.

Install the launcher and the Hugging Face CLI, then download and serve the exact file:

```sh
pip install shifter-launcher huggingface_hub
hf download hif1000/Qwen3.8-27B-GGUF Qwen3.8-27B-SQ8.gguf --local-dir .
shifter serve -m ./Qwen3.8-27B-SQ8.gguf
```
