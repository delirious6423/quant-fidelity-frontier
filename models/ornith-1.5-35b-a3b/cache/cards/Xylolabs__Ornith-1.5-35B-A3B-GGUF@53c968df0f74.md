---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
- ko
tags:
- gguf
- llama-cpp
- quantized
- ornith
---

<div align="center">

<img class="block dark:hidden mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="256" height="40">
<img class="hidden dark:block mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg" alt="Xylolabs" width="256" height="40">

<h1>Ornith-1.5-35B-A3B GGUF</h1>

[![Base model](https://img.shields.io/badge/base-ornith--ai%2FOrnith--1.5--35B--A3B-blue)](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)
[![Formats](https://img.shields.io/badge/formats-Q4__K__M-5B2C83)](#files)
[![License](https://img.shields.io/badge/license-mit-green)](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF/blob/main/LICENSE)
[![Code](https://img.shields.io/badge/code-llama.cpp-black)](https://github.com/ggml-org/llama.cpp/tree/cd959bae99ff4bed22bef2604f45241c09bbb8c8)

</div>

GGUF quants of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) for llama.cpp, on CUDA, Metal or CPU.


## Files

- `Ornith-1.5-35B-A3B-<QUANT>.gguf` is one file per quant.
- Contents: Each file holds the full language model plus the original tokenizer and chat template.

| File | Parts | Size |
|---|---:|---:|
| [Ornith-1.5-35B-A3B-Q4_K_M.gguf](./Ornith-1.5-35B-A3B-Q4_K_M.gguf) | 1 | 21.71 GB |

## How to run

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout cd959bae99ff4bed22bef2604f45241c09bbb8c8
cmake -B build -DCMAKE_BUILD_TYPE=Release        # add -DGGML_CUDA=ON for NVIDIA GPUs
cmake --build build -j --target llama-cli llama-server

./build/bin/llama-cli -m Ornith-1.5-35B-A3B-Q4_K_M.gguf --jinja -c 8192 -ngl 99
```

`llama-server` takes the same flags.

## Accuracy

Mean KL and top-1 agreement use the same Transformers BF16 reference on English and Korean text.

| Provider | Quant | Size | Mean KL | Top-1 | English KL | Top-1 | Korean KL | Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Xylolabs | Q4_K_M | 21.71 GB | 0.079160 | 87.63% | 0.080474 | 88.32% | 0.077846 | 86.93% |
| AtomicChat | AD-Q5_K-IQ4_XS | 21.47 GB | 0.032230 | 91.34% | 0.035208 | 91.62% | 0.029252 | 91.06% |
| bartowski | Q4_K_S | 21.07 GB | 0.047878 | 90.25% | 0.051625 | 91.21% | 0.044132 | 89.30% |
| mradermacher | Q4_K_S | 20.37 GB | 0.085931 | 86.93% | 0.086862 | 87.71% | 0.085000 | 86.15% |
| mradermacher | Q4_K_S (i1) | 20.37 GB | 0.059021 | 88.80% | 0.059352 | 89.55% | 0.058691 | 88.06% |

See [accuracy-by-size.csv](./accuracy-by-size.csv) for all publishers' scores.

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF/resolve/main/accuracy-mean-kl-dark.png" alt="Ornith-1.5-35B-A3B-GGUF mean KL divergence">

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF/resolve/main/accuracy-top1-dark.png" alt="Ornith-1.5-35B-A3B-GGUF top-1 accuracy">

## Which file for your hardware

| Hardware | Memory | File | Context |
|---|---|---|---:|
| RTX 4090 / RTX 3090 | 24 GB | offload | 32K |
| RTX 5090 | 32 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 128K |
| RTX 6000 Ada, or 2 x 24 GB | 48 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| One H100 | 80 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| RTX PRO 6000 Blackwell (GDDR7) | 96 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| DGX Spark | 128 GB unified | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| Mac Studio M5 Max | 128 GB unified | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| One H200 (HBM3e) | 141 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| One B200 | 192 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| Mac Studio M5 Ultra | 256 GB unified | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| Mac Studio M5 Ultra | 512 GB unified | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |
| One B300 (HBM3e) | 288 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (21.7 GB) | 256K |

Offload: `./build/bin/llama-server -m Ornith-1.5-35B-A3B-Q4_K_M.gguf --jinja -ngl 99 --n-cpu-moe 40 -c 32768` keeps the expert weights in system RAM.

## License and notices

MIT License, copied in `LICENSE`. We converted the weights to GGUF and quantized them.


## Citation

Use the citation provided by the [original Ornith model
card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B):

```bibtex
@misc{ornith_1_5,
    title = {{Ornith-1.5}: From Self-Scaffolding to Self-Improvement},
    url = {https://ornith.ai/ornith_1_5.html},
    author = {{Ornith Team}},
    year = {2026}
}
```

## Updates

- 2026-12-03: Added English and Korean accuracy results, CSV, and two charts.
- 2026-11-28: Spelled out the 24 GB offload command.
- 2026-11-22: Added a hardware recommendation table.
