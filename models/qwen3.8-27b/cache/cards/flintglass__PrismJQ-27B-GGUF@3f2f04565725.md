---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- quantized
- q4_k_m
- llama.cpp
- ollama
- jq
- json
- devops
- cli
- flintglass
datasets:
- flintglass/PrismJQ-Hard-Corpus
---

# Flintglass `PrismJQ-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 55)

> **Source PEFT LoRA Adapter:** [`flintglass/PrismJQ-27B`](https://huggingface.co/flintglass/PrismJQ-27B)

## Overview

**`flintglass/PrismJQ-27B`** (Wave 55) is a 100% Apache-2.0 **Official `jq 1.7` JSON Transformation & Pipeline Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismJQ-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismJQ-Hard-Corpus) (`3,200` train / `300` val / `500` held-out `hard_test`). Every filter is verified live via official **`jq-1.7.1`** across both visible JSON inputs and withheld adversarial hidden JSON payloads (`null`s, missing optional keys, empty arrays `[]`, ties, and duplicate IDs).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-JQ (Visible + Hidden Exact JSON Equality) Pass@1:** `17.00%` -> **`24.80%`** (**`+7.80 pts`**)
- **Clean Execution Rate:** `71.0%` -> **`89.0%`**
- **Average Output Tokens:** `319.7` -> **`248.7`** (**`+22.2%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-JQ Pass@1 | Exec Rate | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismJQ-27B` (27B Dense)** | **24.80%** | 89.0% | 41.8% | 24.8% | 248.7 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **17.00%** | 71.0% | 33.0% | 17.0% | 319.7 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **13.20%** | 66.8% | 28.0% | 13.2% | 401.3 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **11.80%** | 50.6% | 21.6% | 11.8% | 226.4 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **11.60%** | 57.4% | 21.8% | 11.6% | 465.2 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **11.40%** | 50.8% | 22.6% | 11.4% | 324.7 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **7.00%** | 26.2% | 15.4% | 7.0% | 1795.9 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismJQ-Hard-Corpus` (synthesized via `google/gemma-4-26b-a4b-it` and verified live via `jq-1.7.1`).
- **Synthetic Disclosure:** Benchmarks self-contained single-filter JSON transformations; streaming `--stream` multi-GB NDJSON and external `jq` modules are outside the evaluated distribution.


## Available Quantizations
- `PrismJQ-27B-Q4_K_M.gguf` (15.59 GB)

## Quick Start (`llama.cpp` / Ollama)
```bash
llama-cli -hf flintglass/PrismJQ-27B-GGUF:Q4_K_M -p "Write a jq filter to group Kubernetes pods by namespace and count CrashLoopBackOff containers."
ollama run hf.co/flintglass/PrismJQ-27B-GGUF:Q4_K_M
```

## License
Apache-2.0
