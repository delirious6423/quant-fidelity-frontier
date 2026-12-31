---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- numpy
- scipy
- scientific-computing
- python
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismNumPy-Hard-Corpus
---

# Flintglass `PrismNumPy-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 59)

> **PEFT LoRA Adapter:** [`flintglass/PrismNumPy-27B`](https://huggingface.co/flintglass/PrismNumPy-27B)

## Overview

**`flintglass/PrismNumPy-27B`** (Wave 59) is a 100% Apache-2.0 **Vectorized NumPy + SciPy Scientific Computing Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismNumPy-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismNumPy-Hard-Corpus). Every solution is live-executed and verified with **NumPy & SciPy** across visible and withheld adversarial hidden numerical accuracy, broadcasting, dtype, and edge-case test suites.

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-NumPy+SciPy Pass@1:** `57.00%` -> **`60.40%`** (**`+3.40 pts`**)
- **Visible / Hidden Pass Rate:** `69.8% / 57.0%` -> **`72.0% / 60.4%`**
- **Average Output Tokens:** `1109.4` -> **`704.9`** (**`+36.5%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=2`).

| Model | All-NumPy+SciPy Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **77.00%** | 99.2% | 89.8% | 77.0% | 1005.1 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **66.40%** | 99.6% | 88.0% | 66.4% | 948.1 |
| **`flintglass/PrismNumPy-27B` (27B Dense)** | **60.40%** | 86.4% | 72.0% | 60.4% | 704.9 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **57.00%** | 81.0% | 69.8% | 57.0% | 1109.4 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **51.60%** | 82.4% | 64.8% | 51.6% | 1292.6 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **43.00%** | 58.8% | 53.2% | 43.0% | 1785.7 |
| Qwen3.6-35B-A3B (`qwen/qwen3.5-35b-a3b`) | **41.00%** | 75.4% | 54.4% | 41.0% | 1433.1 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismNumPy-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with NumPy + SciPy harnesses).
- **Synthetic Disclosure:** Benchmarks self-contained vectorized NumPy/SciPy numerical computing routines without disk I/O, GPU bindings, or external plotting libraries.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismNumPy-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismNumPy-27B-GGUF:Q4_K_M
```

## File
- `PrismNumPy-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
