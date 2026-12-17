---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
language:
- en
- ko
tags:
- gguf
- llama-cpp
- quantized
- qwen38
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Qwen3.8-27B GGUF</h1>

</div>

GGUF quants of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp, on CUDA, Metal or CPU.

## How to run

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
llama-cli -m Qwen3.8-27B-Q5_K_M.gguf --jinja -c 8192 -ngl 99
```

For image input, add a vision projector: `mmproj-Qwen3.8-27B-F16.gguf` (0.928 GB) or the smaller `mmproj-Qwen3.8-27B-Q8_0.gguf` (0.629 GB). Download it beside the language file.

```sh
llama-server -m Qwen3.8-27B-Q5_K_M.gguf --mmproj mmproj-Qwen3.8-27B-F16.gguf --jinja -c 8192 -ngl 99
```

Add `--chat-template-kwargs '{"enable_thinking":false}'` to answer directly, without the reasoning pass. `llama-server` takes the same flags.

Sidecars: `Qwen3.8-27B-Q2_K.imatrix` (13.64 MB), `Qwen3.8-27B-IQ3_S.imatrix` (13.64 MB), `Qwen3.8-27B-Q3_K_M.imatrix` (13.64 MB), `Qwen3.8-27B-Q4_K_M.imatrix` (13.64 MB).

## Accuracy

The plots use WikiText-2 scores with the model's BF16 weights as the reference.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Xylolabs Q8_0** | 29.047 GB | 0.000867 | 98.672% | 0.002304 | 99.059% | 0.001067 | 98.794% |
| **Xylolabs Q6_K** | 24.168 GB | 0.001277 | 98.446% | 0.002421 | 98.431% | 0.002040 | 98.431% |
| **Xylolabs Q5_K_M** | 19.869 GB | 0.003144 | 97.559% | 0.006818 | 97.569% | 0.006067 | 97.255% |
| **Xylolabs Q4_K_M** | 16.564 GB | 0.007451 | 96.123% | 0.014151 | 96.510% | 0.018714 | 95.804% |
| **Xylolabs Q4_K_S** | 15.342 GB | 0.011513 | 95.225% | 0.017392 | 95.912% | 0.027577 | 94.667% |
| **Xylolabs IQ4_XS-imat** | 15.309 GB | 0.017617 | 94.157% | 0.032862 | 94.598% | 0.032699 | 93.775% |
| **Xylolabs Q3_K_M** | 13.142 GB | 0.024496 | 93.088% | 0.035113 | 94.569% | 0.061258 | 92.108% |
| **Xylolabs IQ3_M** | 12.595 GB | 0.027598 | 92.863% | 0.039330 | 94.078% | 0.066934 | 91.686% |
| **Xylolabs IQ3_S** | 12.041 GB | 0.034623 | 92.000% | 0.049603 | 93.931% | 0.080145 | 90.618% |
| **Xylolabs Q2_K** | 9.949 GB | 0.083321 | 87.824% | 0.106677 | 89.608% | 0.182746 | 85.578% |

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="./accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="./accuracy-top1-dark.png" alt="Top-1 agreement with BF16 by file size">

## Hardware

| Memory | File | Context |
|---|---|---:|
| 24 GB | `Qwen3.8-27B-Q4_K_M.gguf` (16.6 GB) | 32K |
| 32 GB | `Qwen3.8-27B-Q6_K.gguf` (24.2 GB) | 32K |
| 48 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 128K |

## License

Apache License 2.0, copied in `LICENSE`. We converted the weights to GGUF and quantized them.
