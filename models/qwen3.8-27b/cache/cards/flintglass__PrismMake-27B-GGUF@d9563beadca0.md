---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- makefile
- gnu-make
- build-systems
- devops
- linux
- ci-cd
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismMake-Hard-Corpus
---

# Flintglass `PrismMake-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 66)

> **PEFT LoRA Adapter:** [`flintglass/PrismMake-27B`](https://huggingface.co/flintglass/PrismMake-27B)

## Overview

**`flintglass/PrismMake-27B`** (Wave 66) is a 100% Apache-2.0 **Live GNU Make 4.3 Build Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismMake-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismMake-Hard-Corpus). Every generated `Makefile` is executed live with official **GNU Make 4.3** in isolated build workspaces against **both visible and adversarial hidden workspace fixtures** (pattern rules, automatic variables `$@`/`$<`/`$^`, order-only prerequisites `|`, `.PHONY` targets, incremental rebuild/up-to-date checks, `.ONESHELL`, multi-directory VPATH/stamp builds, variable overrides `?=`/target-specific variables, and `clean` hygiene).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Make Pass@1 (Visible + Hidden Workspaces):** `85.20%` -> **`87.20%`** (**`+2.00 pts`**)
- **Visible / Hidden Pass Rate:** `88.2% / 85.2%` -> **`89.0% / 87.2%`**
- **Average Output Tokens:** `343.6` -> **`301.2`** (**`+12.3%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=2`).

| Model | All-Make Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismMake-27B` (27B Dense)** | **87.20%** | 99.6% | 89.0% | 87.2% | 301.2 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **86.00%** | 99.2% | 90.0% | 86.0% | 397.0 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **85.20%** | 98.8% | 88.2% | 85.2% | 343.6 |
| Qwen3.8-27B (`qwen/qwen3.8-27b`) | **81.40%** | 98.8% | 84.6% | 81.4% | 367.6 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **81.00%** | 100.0% | 84.4% | 81.0% | 386.1 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **81.00%** | 99.2% | 84.8% | 81.0% | 673.0 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **79.40%** | 98.8% | 83.2% | 79.4% | 485.1 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismMake-Hard-Corpus` (synthesized via Apache-2.0 teachers `google/gemma-4-26b-a4b-it` / `openai/gpt-oss-120b` and live-verified with GNU Make 4.3 on dual visible & hidden workspaces).
- **Synthetic Disclosure:** Benchmarks self-contained local GNU Make workspaces (tabs, pattern rules, incremental rebuilds, stamp files, target-specific variables) without external network downloads or remote artifact registries.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismMake-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismMake-27B-GGUF:Q4_K_M
```

## File
- `PrismMake-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
