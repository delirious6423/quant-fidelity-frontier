---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- quantized
- q4_k_m
- llama.cpp
- ollama
- prism-systems-v2
- cpp
- cpp20
- go
- rust
- typescript
- fastapi
- compiler-verified
- polyglot
- flintglass
datasets:
- flintglass/PrismCpp-Hard-Corpus
- flintglass/PrismGo-Hard-Corpus
- flintglass/PrismRust-Hard-Corpus
- flintglass/PrismTS-Hard-Corpus
- flintglass/PrismFastAPI-Hard-Corpus
---

# Flintglass `PrismSystems-v2-27B-GGUF` (`Q4_K_M`, `15.84 GB` — Wave 52)

> **Source PEFT LoRA Adapter:** [`flintglass/PrismSystems-v2-27B`](https://huggingface.co/flintglass/PrismSystems-v2-27B)

## Overview

**`flintglass/PrismSystems-v2-27B`** (Wave 52) is a 100% Apache-2.0 **Unified 5-Language Live-Compiler Systems & Backend Super-Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on **10,000 live-compiler-verified tasks** spanning five production languages verified simultaneously by their official compilers and runtime sanitizers:

1. **C++20 (GCC `g++ 11.4.0`):** `-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -D_GLIBCXX_DEBUG`
2. **Go 1.23.4:** `go vet` + `go test -race` concurrency & race-detector verification
3. **Rust 1.84.0:** `rustc --edition 2021 -D warnings --test` + `#![forbid(unsafe_code)]`
4. **TypeScript 5.7.2:** `tsc --strict --noUncheckedIndexedAccess --noImplicitOverride` + Node.js `v22.12.0 --test`
5. **Python FastAPI:** Live `TestClient(create_app())` + Pydantic v2 + visible & withheld hidden HTTP tests

## Verified 5-Language Held-Out Results (`n=1000`, Identical Base vs Trained)

- **5-Language Macro Pass@1:** `54.20%` -> **`70.30%`** (**`+16.10 pts`**)
- **Average Output Tokens:** `1079.8` -> **`823.0`** (**`+23.8%` token reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`); ZERO regressions across all 5 live compilers!

| Language / Live Compiler Oracle | Source Corpus | Held-Out `n` | Base Pass@1 | `PrismSystems-v2-27B` Pass@1 | Delta | Avg Tokens |
|---|---|---:|---:|---:|---:|---:|
| **C++20 (`g++ -Werror -fsanitize=undefined -D_GLIBCXX_DEBUG`)** | `flintglass/PrismCpp-Hard-Corpus` | 200 | 41.50% | **67.00%** | **+25.50 pts** | 1160.3 -> 885.0 |
| **Go 1.23.4 (`go vet` + `go test -race`)** | `flintglass/PrismGo-Hard-Corpus` | 200 | 82.00% | **85.50%** | **+3.50 pts** | 863.9 -> 659.9 |
| **Rust 1.84.0 (`rustc -D warnings` + `forbid(unsafe_code)`)** | `flintglass/PrismRust-Hard-Corpus` | 200 | 28.50% | **50.50%** | **+22.00 pts** | 1140.9 -> 791.3 |
| **TypeScript 5.7.2 (`tsc --strict` + Node 22 `--test`)** | `flintglass/PrismTS-Hard-Corpus` | 200 | 48.50% | **64.50%** | **+16.00 pts** | 1226.6 -> 959.2 |
| **Python FastAPI (`TestClient` + Pydantic v2)** | `flintglass/PrismFastAPI-Hard-Corpus` | 200 | 70.50% | **84.00%** | **+13.50 pts** | 1007.5 -> 819.4 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained exclusively on Flintglass Apache-2.0 compiler-verified corpora (`PrismCpp-Hard-Corpus`, `PrismGo-Hard-Corpus`, `PrismRust-Hard-Corpus`, `PrismTS-Hard-Corpus`, `PrismFastAPI-Hard-Corpus`) synthesized via Apache-2.0 teachers (`google/gemma-4-26b-a4b-it`, `openai/gpt-oss-120b`).
- **Synthetic Distribution Disclosure:** Evaluation covers self-contained single-module tasks per language (`g++`, `go`, `rustc`, `tsc`+`node`, `FastAPI`); multi-crate/multi-TU build systems and external network services are outside the benchmark scope.


## Available Quantizations
- `PrismSystems-v2-27B-Q4_K_M.gguf` (15.84 GB)

## Quick Start (`llama.cpp` / Ollama)
```bash
llama-cli -hf flintglass/PrismSystems-v2-27B-GGUF:Q4_K_M -p "Implement a C++20 header-only LRU cache with O(1) get/put and zero warnings."
ollama run hf.co/flintglass/PrismSystems-v2-27B-GGUF:Q4_K_M
```

## License
Apache-2.0
