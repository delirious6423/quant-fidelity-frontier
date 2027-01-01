---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- awk
- sed
- linux
- devops
- cli
- bash
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismAwk-Hard-Corpus
---

# Flintglass `PrismAwk-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 65)

> **PEFT LoRA Adapter:** [`flintglass/PrismAwk-27B`](https://huggingface.co/flintglass/PrismAwk-27B)

## Overview

**`flintglass/PrismAwk-27B`** (Wave 65) is a 100% Apache-2.0 **Live `awk` + `sed` Unix Stream & Log Processing Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismAwk-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismAwk-Hard-Corpus). Every non-interactive Bash + `awk`/`sed` script is live-executed inside isolated temporary directories against **both visible and adversarial hidden input files** (log aggregation, multi-file joins, stateful range extraction, CSV/TSV normalization, regex transforms, sed hold-space/branching, column reordering, deduplication, and streaming statistics).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Awk Pass@1 (Visible + Hidden Files):** `81.00%` -> **`87.20%`** (**`+6.20 pts`**)
- **Visible / Hidden Pass Rate:** `82.4% / 81.0%` -> **`88.6% / 87.2%`**
- **Average Output Tokens:** `380.5` -> **`355.5`** (**`+6.6%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=2`).

| Model | All-Awk Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismAwk-27B` (27B Dense)** | **87.20%** | 97.8% | 88.6% | 87.2% | 355.5 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **81.00%** | 93.4% | 82.4% | 81.0% | 380.5 |
| Qwen3.8-27B (`qwen/qwen3.8-27b`) | **79.40%** | 92.2% | 80.8% | 79.4% | 396.9 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **76.80%** | 95.4% | 78.2% | 76.8% | 374.2 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **72.80%** | 89.4% | 74.2% | 72.8% | 446.9 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **71.20%** | 96.2% | 73.6% | 71.2% | 360.0 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **61.80%** | 91.4% | 63.6% | 61.8% | 557.9 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismAwk-Hard-Corpus` (synthesized via Apache-2.0 teachers `google/gemma-4-26b-a4b-it` / `openai/gpt-oss-120b` and live-verified with GNU `awk` and `sed` on dual visible & hidden file fixtures).
- **Synthetic Disclosure:** Benchmarks self-contained local text/log processing fixtures in isolated temporary directories without external network I/O or interactive terminal dependencies.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismAwk-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismAwk-27B-GGUF:Q4_K_M
```

## File
- `PrismAwk-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
