---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- quantized
- q4_k_m
- llama.cpp
- ollama
- duckdb
- sql
- analytics
- data-engineering
- flintglass
datasets:
- flintglass/PrismDuckDB-Hard-Corpus
---

# Flintglass `PrismDuckDB-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 54)

> **Source PEFT LoRA Adapter:** [`flintglass/PrismDuckDB-27B`](https://huggingface.co/flintglass/PrismDuckDB-27B)

## Overview

**`flintglass/PrismDuckDB-27B`** (Wave 54) is a 100% Apache-2.0 **Modern DuckDB Analytical SQL Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismDuckDB-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismDuckDB-Hard-Corpus) (`3,200` train / `300` val / `500` held-out `hard_test`). Every query is verified live inside official **DuckDB** against both visible seed databases and withheld adversarial hidden databases (NULLs, exact ties, unmatched joins, boundary timestamps, and duplicate keys).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-DuckDB (Visible + Hidden Exact Result) Pass@1:** `28.40%` -> **`45.80%`** (**`+17.40 pts`**)
- **Clean Execution Rate:** `68.0%` -> **`88.6%`**
- **Average Output Tokens:** `524.1` -> **`426.9`** (**`+18.5%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-DuckDB Pass@1 | Exec Rate | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismDuckDB-27B` (27B Dense)** | **45.80%** | 88.6% | 62.6% | 45.8% | 426.9 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **37.40%** | 78.4% | 54.2% | 37.4% | 586.5 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **33.80%** | 69.8% | 48.4% | 33.8% | 1855.2 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **33.20%** | 72.2% | 45.6% | 33.2% | 502.5 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **32.20%** | 75.2% | 49.8% | 32.2% | 573.6 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **28.40%** | 68.0% | 42.8% | 28.4% | 524.1 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **28.20%** | 64.2% | 40.2% | 28.2% | 696.6 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismDuckDB-Hard-Corpus` (synthesized via `google/gemma-4-26b-a4b-it` and verified live via DuckDB).
- **Synthetic Disclosure:** Benchmarks self-contained in-memory analytical SQL schemas; external S3/Parquet I/O and DuckDB extensions are outside the evaluated distribution.


## Available Quantizations
- `PrismDuckDB-27B-Q4_K_M.gguf` (15.59 GB)

## Quick Start (`llama.cpp` / Ollama)
```bash
llama-cli -hf flintglass/PrismDuckDB-27B-GGUF:Q4_K_M -p "Write a DuckDB query using ASOF JOIN and QUALIFY to compute per-customer latest conversion attribution."
ollama run hf.co/flintglass/PrismDuckDB-27B-GGUF:Q4_K_M
```

## License
Apache-2.0
