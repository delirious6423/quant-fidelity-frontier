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

[![Base model](https://img.shields.io/badge/base-Qwen%2FQwen3.8--27B-blue)](https://huggingface.co/Qwen/Qwen3.8-27B)
[![Formats](https://img.shields.io/badge/formats-Q8__0%20Q6__K%20Q5__K__M%20Q4__K__M%20Q4__K__S%20IQ4__XS--imat%20Q3__K__M%20IQ3__M%20IQ3__S%20Q2__K-5B2C83)](#files)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://huggingface.co/Xylolabs/Qwen3.8-27B-GGUF/blob/main/LICENSE)
[![Code](https://img.shields.io/badge/code-llama.cpp-black)](https://github.com/ggml-org/llama.cpp/tree/cd959bae99ff4bed22bef2604f45241c09bbb8c8)

</div>

GGUF quants of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp, on CUDA, Metal or CPU.


## Files

| File | Parts | Size |
|---|---:|---:|
| `Qwen3.8-27B-Q8_0.gguf` | 1 | 29.047 GB |
| `Qwen3.8-27B-Q6_K.gguf` | 1 | 24.168 GB |
| `Qwen3.8-27B-Q5_K_M.gguf` | 1 | 19.869 GB |
| `Qwen3.8-27B-Q4_K_M.gguf` | 1 | 16.564 GB |
| `Qwen3.8-27B-Q4_K_S.gguf` | 1 | 15.342 GB |
| `Qwen3.8-27B-IQ4_XS-imat.gguf` | 1 | 15.309 GB |
| `Qwen3.8-27B-Q3_K_M.gguf` | 1 | 13.142 GB |
| `Qwen3.8-27B-IQ3_M.gguf` | 1 | 12.595 GB |
| `Qwen3.8-27B-IQ3_S.gguf` | 1 | 12.041 GB |
| `Qwen3.8-27B-Q2_K.gguf` | 1 | 9.949 GB |
| `mmproj-Qwen3.8-27B-F16.gguf` | 1 | 0.928 GB |
| `mmproj-Qwen3.8-27B-Q8_0.gguf` | 1 | 0.629 GB |
| `Qwen3.8-27B-Q2_K.imatrix` | 1 | 13.64 MB |
| `Qwen3.8-27B-IQ3_S.imatrix` | 1 | 13.64 MB |
| `Qwen3.8-27B-Q3_K_M.imatrix` | 1 | 13.64 MB |
| `Qwen3.8-27B-Q4_K_M.imatrix` (used for Q4_K_M) | 1 | 13.64 MB |
| `Qwen3.8-27B-chat2.imatrix` | 1 | 27.30 MB |
| `Qwen3.8-27B-imat.imatrix` | 1 | 27.30 MB |
| `Qwen3.8-27B-chat.imatrix` | 1 | 27.30 MB |

## How to run

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout cd959bae99ff4bed22bef2604f45241c09bbb8c8
cmake -B build -DCMAKE_BUILD_TYPE=Release        # add -DGGML_CUDA=ON for NVIDIA GPUs
cmake --build build -j --target llama-cli llama-server

./build/bin/llama-cli -m Qwen3.8-27B-Q5_K_M.gguf --jinja -c 8192 -ngl 99
```

For image input, add a vision projector: `mmproj-Qwen3.8-27B-F16.gguf` (0.928 GB) or the smaller `mmproj-Qwen3.8-27B-Q8_0.gguf` (0.629 GB). Download it beside the language file.

```sh
./build/bin/llama-server -m Qwen3.8-27B-Q5_K_M.gguf --mmproj mmproj-Qwen3.8-27B-F16.gguf --jinja -c 8192 -ngl 99
```

Add `--chat-template-kwargs '{"enable_thinking":false}'` to answer directly, without the reasoning pass. `llama-server` takes the same flags.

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

All files and rivals: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="./accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="./accuracy-top1-dark.png" alt="Top-1 agreement with BF16 by file size">

## Which file for your hardware

| Hardware | Memory | File | Context |
|---|---|---|---:|
| RTX 4090 / RTX 3090 | 24 GB | `Qwen3.8-27B-Q4_K_M.gguf` (16.6 GB) | 32K |
| RTX 5090 | 32 GB | `Qwen3.8-27B-Q6_K.gguf` (24.2 GB) | 32K |
| RTX 6000 Ada, or 2 x 24 GB | 48 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 128K |
| One H100 | 80 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| RTX PRO 6000 Blackwell (GDDR7) | 96 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| DGX Spark | 128 GB unified | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| Mac Studio M5 Max | 128 GB unified | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| One 141 GB datacenter GPU | 141 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| One B200 | 192 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| Mac Studio M5 Ultra | 256 GB unified | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| Mac Studio M5 Ultra | 512 GB unified | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |
| One B300 (HBM3e) | 288 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 256K |

## License and notices

Apache License 2.0, copied in `LICENSE`. We converted the weights to GGUF and quantized them.

## Updates

- 2026-12-09: Upgraded `Q6_K` (24.168 GB, wiki 0.001277, chat 0.002421, held 0.002040, mean 0.001913, 7/7 answers) with full-Hessian block OBS and intra-block column GPTQ; refreshed `accuracy-by-size.csv`, `BENCHMARKS.md`, charts, and `MANIFEST`.
- 2026-12-08: Upgraded `Q3_K_M` (13.14 GB, mean KL 0.04029) using Full-Hessian Block-OBS + Intra-Block GPTQ; updated `accuracy-by-size.csv`, benchmark charts, `BENCHMARKS.md` and `MANIFEST`.
- 2026-12-08: Upgraded `Q5_K_M` (19.87 GB, mean KL 0.00534) using Full-Hessian Block-OBS + Intra-Block GPTQ; updated `accuracy-by-size.csv`, benchmark charts, `BENCHMARKS.md` and `MANIFEST`.
- 2026-12-08: Upgraded `Q4_K_S` (15.34 GB, mean KL 0.01883), `IQ3_M` (12.59 GB, mean KL 0.04462) using Full-Hessian Block-OBS + Intra-Block GPTQ; updated `accuracy-by-size.csv`, benchmark charts, `BENCHMARKS.md` and `MANIFEST`.
- 2026-12-06: Upgraded `Q6_K` (24.87 GB, mean KL 0.00205), `Q5_K_M` (19.86 GB, mean KL 0.00606) using Full-Hessian Block-OBS + Intra-Block GPTQ; updated `accuracy-by-size.csv` and `MANIFEST`.
- 2026-12-05: Moved the full comparison to BENCHMARKS.md.
- 2026-12-03: Rebuilt the accuracy table, CSV and charts.
- 2026-12-02: Replaced IQ3_S; Wiki KL 0.037892 to 0.034623, Chat 0.055729 to 0.049603, held-out 0.091951 to 0.080145.

