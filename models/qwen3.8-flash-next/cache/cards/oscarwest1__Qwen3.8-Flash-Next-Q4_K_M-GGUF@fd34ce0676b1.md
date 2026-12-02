---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- qwen
- llama.cpp
- q4_k_m
- quantized
---

# Qwen3.8-Flash-Next-Q4_K_M-GGUF

Quantized directly from the official Qwen model weights
using llama.cpp.

## Model Details

| Property | Value |
|---|---|
| Original model | Qwen/Qwen3.8-Flash-Next |
| Format | GGUF |
| Quantization | Q4_K_M |
| Original precision | BF16 |
| Original GGUF size | 334.6 GiB |
| Quantized size | 112.8 GiB |
| Average bits per weight | 5.3961 |
| Tensor count | 1086 |
| Quantization tool | llama.cpp |

## Conversion

Official Safetensors -> BF16 GGUF -> Q4_K_M GGUF.

No third-party quantized weights were used.

## CPU Performance

Tested on an AMD EPYC 7402P server using 24 threads.

| Benchmark | Performance |
|---|---:|
| Prompt processing | 21.6 tokens/sec |
| Token generation | 10.1 tokens/sec |
| GPU offloading | None |
| Context size | 4096 |

These are preliminary local inference measurements.

## Usage

Download all GGUF shards and load the first shard
using a compatible llama.cpp build.

All shards must remain in the same directory.

This release contains language model weights.
Multimodal inference has not been tested.

## Credits and License

Original model:
https://huggingface.co/Qwen/Qwen3.8-Flash-Next

Quantized and published by oscarwest1.

All original model credits belong to the Qwen team.
Distributed under the Qwen Community License 1.0.

---

I miss you NYZ
