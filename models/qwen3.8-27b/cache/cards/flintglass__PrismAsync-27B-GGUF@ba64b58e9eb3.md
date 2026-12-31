---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- asyncio
- python
- concurrency
- systems
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismAsync-Hard-Corpus
---

# Flintglass `PrismAsync-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 62)

> **PEFT LoRA Adapter:** [`flintglass/PrismAsync-27B`](https://huggingface.co/flintglass/PrismAsync-27B)

## Overview

**`flintglass/PrismAsync-27B`** (Wave 62) is a 100% Apache-2.0 **Python `asyncio` Concurrency Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismAsync-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismAsync-Hard-Corpus). Every implementation is live-executed against visible and adversarial hidden Python `asyncio` harnesses verifying real concurrency limits, cancellation propagation, timeout handling, backpressure, and zero leaked background tasks.

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Async Pass@1 (Visible + Hidden Concurrency Suites):** `40.60%` -> **`52.00%`** (**`+11.40 pts`**)
- **Visible / Hidden Pass Rate:** `59.2% / 40.6%` -> **`71.2% / 52.0%`**
- **Average Output Tokens:** `937.6` -> **`854.8`** (**`+8.8%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=2`).

| Model | All-Async Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismAsync-27B` (27B Dense)** | **52.00%** | 93.0% | 71.2% | 52.0% | 854.8 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **51.20%** | 98.0% | 70.6% | 51.2% | 898.2 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **40.60%** | 93.6% | 59.2% | 40.6% | 937.6 |
| Qwen3.8-27B (`qwen/qwen3.8-27b`) | **39.20%** | 94.6% | 58.6% | 39.2% | 963.9 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **31.80%** | 90.0% | 51.2% | 31.8% | 1414.3 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **25.20%** | 84.0% | 44.4% | 25.2% | 1370.7 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **19.80%** | 80.2% | 35.8% | 19.8% | 1312.2 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismAsync-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and double-run live-verified on Python 3.10 `asyncio`).
- **Synthetic Disclosure:** Benchmarks self-contained in-memory Python `asyncio` concurrency primitives without external sockets, disk I/O, or OS threads.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismAsync-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismAsync-27B-GGUF:Q4_K_M
```

## File
- `PrismAsync-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
