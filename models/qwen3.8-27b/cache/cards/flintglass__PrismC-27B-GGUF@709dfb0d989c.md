---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- c
- c17
- gcc
- ubsan
- compiler-verified
- systems-programming
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismC-Hard-Corpus
---

# Flintglass `PrismC-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 57)

> **PEFT LoRA Adapter:** [`flintglass/PrismC-27B`](https://huggingface.co/flintglass/PrismC-27B)

## Overview

**`flintglass/PrismC-27B`** (Wave 57) is a 100% Apache-2.0 **ISO C17 Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismC-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismC-Hard-Corpus). Every solution is compiled and executed live with official GCC `gcc` using **`-std=c17 -O2 -Wall -Wextra -Werror -Wshadow -fsanitize=undefined -fno-sanitize-recover=all -lm`** across visible and withheld adversarial hidden unit tests.

## Verified `hard_test` Results (`n=313`, Identical Base vs Trained)

- **All-C17 (`-Werror` + UBSan) Pass@1:** `27.80%` -> **`39.30%`** (**`+11.50 pts`**)
- **Zero-Warning Compile Rate:** `59.1%` -> **`78.6%`**
- **Visible / Hidden Pass Rate:** `49.5% / 27.8%` -> **`71.9% / 39.3%`**
- **Average Output Tokens:** `1078.3` -> **`902.8`** (**`+16.3%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-C17 Pass@1 | Zero-Warn Compile | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **43.13%** | 78.0% | 73.8% | 43.1% | 1310.6 |
| **`flintglass/PrismC-27B` (27B Dense)** | **39.30%** | 78.6% | 71.9% | 39.3% | 902.8 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **37.06%** | 73.2% | 60.4% | 37.1% | 1117.7 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **27.80%** | 59.1% | 49.5% | 27.8% | 1078.3 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **24.28%** | 50.2% | 43.5% | 24.3% | 1600.4 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **17.57%** | 26.2% | 26.8% | 17.6% | 1952.5 |
| Qwen3.6-35B-A3B (`qwen/qwen3.5-35b-a3b`) | **14.06%** | 34.8% | 26.5% | 14.1% | 1586.9 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismC-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with GCC C17 `-Werror` + UBSan).
- **Synthetic Disclosure:** Benchmarks self-contained pure-C17 standard-library headers and algorithms; multi-file build systems, POSIX sockets, and third-party C libraries are outside the evaluated distribution.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismC-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismC-27B-GGUF:Q4_K_M
```

## File
- `PrismC-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
