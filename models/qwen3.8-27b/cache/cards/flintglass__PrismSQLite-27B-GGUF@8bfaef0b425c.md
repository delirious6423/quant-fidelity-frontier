---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- sqlite
- sqlite3
- sql
- fts5
- json1
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismSQLite-Hard-Corpus
---

# Flintglass `PrismSQLite-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 61)

> **PEFT LoRA Adapter:** [`flintglass/PrismSQLite-27B`](https://huggingface.co/flintglass/PrismSQLite-27B)

## Overview

**`flintglass/PrismSQLite-27B`** (Wave 61) is a 100% Apache-2.0 **SQLite 3.40+ Database Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismSQLite-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismSQLite-Hard-Corpus). Every query and DDL/DML/trigger script is live-executed against **both a visible database and an adversarial hidden database** in isolated SQLite 3.40+ (`PRAGMA foreign_keys = ON`, FTS5, JSON1, window functions, recursive CTEs, `STRICT` tables, `UPSERT ... RETURNING`, and triggers).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-SQLite Pass@1 (Visible + Hidden DB):** `67.20%` -> **`80.20%`** (**`+13.00 pts`**)
- **Visible / Hidden Pass Rate:** `68.0% / 67.2%` -> **`81.8% / 80.2%`**
- **Average Output Tokens:** `452.8` -> **`335.8`** (**`+25.8%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-SQLite Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismSQLite-27B` (27B Dense)** | **80.20%** | 100.0% | 81.8% | 80.2% | 335.8 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **67.20%** | 100.0% | 68.0% | 67.2% | 452.8 |
| Qwen3.8-27B (`qwen/qwen3.8-27b`) | **67.00%** | 100.0% | 67.6% | 67.0% | 452.4 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **57.80%** | 100.0% | 58.6% | 57.8% | 568.1 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **52.20%** | 100.0% | 52.4% | 52.2% | 699.3 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **51.20%** | 100.0% | 51.6% | 51.2% | 612.0 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **48.40%** | 100.0% | 49.2% | 48.4% | 642.9 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismSQLite-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with SQLite 3.40+ on dual visible & hidden databases).
- **Synthetic Disclosure:** Benchmarks self-contained in-memory SQLite 3.40+ SQL tasks without external disk attachments or loadable C extensions.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismSQLite-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismSQLite-27B-GGUF:Q4_K_M
```

## File
- `PrismSQLite-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
