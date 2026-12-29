---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- quantized
- q4_k_m
- llama.cpp
- ollama
- cpp
- cpp20
- ubsan
- compiler-verified
- flintglass
datasets:
- flintglass/PrismCpp-Hard-Corpus
---

# Flintglass `PrismCpp-27B-GGUF` (`Q4_K_M`, `15.84 GB` — Wave 50)

> **Source PEFT LoRA Adapter:** [`flintglass/PrismCpp-27B`](https://huggingface.co/flintglass/PrismCpp-27B)

## Overview

**`flintglass/PrismCpp-27B`** (Wave 50) is a 100% Apache-2.0 modern **C++20 Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismCpp-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismCpp-Hard-Corpus) (`3,200` train / `300` val / `500` held-out `hard_test`). Every solution is verified live via official GCC `g++` with **`-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -D_GLIBCXX_DEBUG`** across visible and withheld adversarial hidden unit tests.

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Cpp20 (`-Werror` + UBSan + `_GLIBCXX_DEBUG`) Pass@1:** `41.00%` -> **`74.80%`** (**`+33.80 pts`**)
- **Zero-Warning Compile Rate:** `62.6%` -> **`90.4%`**
- **Average Output Tokens:** `1158.1` -> **`905.8`** (**`+21.8%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-Cpp20 Pass@1 | Zero-Warn Compile | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismCpp-27B` (27B Dense)** | **74.80%** | 90.4% | 88.6% | 74.8% | 905.8 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **61.40%** | 73.8% | 73.6% | 61.4% | 1323.0 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **57.60%** | 79.4% | 76.8% | 57.6% | 2090.0 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **45.80%** | 73.4% | 66.2% | 45.8% | 1200.9 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **41.00%** | 62.6% | 55.8% | 41.0% | 1158.1 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **29.40%** | 50.6% | 46.4% | 29.4% | 1621.9 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **25.20%** | 49.6% | 42.8% | 25.2% | 1432.6 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismCpp-Hard-Corpus` (synthesized via Apache-2.0 teachers and live-verified with GCC `g++` C++20 + UBSan + `_GLIBCXX_DEBUG`).
- **Synthetic Disclosure:** Benchmarks self-contained pure-STL C++20 headers; multi-translation-unit CMake projects and third-party C++ libraries are outside the evaluated distribution.


## Available Quantizations
- `PrismCpp-27B-Q4_K_M.gguf` (15.84 GB)

## Quick Start (`llama.cpp` / Ollama)
```bash
llama-cli -hf flintglass/PrismCpp-27B-GGUF:Q4_K_M -p "Implement a C++20 header-only lock-free style ring buffer with zero warnings."
ollama run hf.co/flintglass/PrismCpp-27B-GGUF:Q4_K_M
```

## License
Apache-2.0
