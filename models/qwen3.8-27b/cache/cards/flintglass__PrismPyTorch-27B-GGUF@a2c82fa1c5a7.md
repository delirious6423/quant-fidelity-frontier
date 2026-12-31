---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- pytorch
- deep-learning
- autograd
- transformers
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismPyTorch-Hard-Corpus
---

# Flintglass `PrismPyTorch-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 60)

> **PEFT LoRA Adapter:** [`flintglass/PrismPyTorch-27B`](https://huggingface.co/flintglass/PrismPyTorch-27B)

## Overview

**`flintglass/PrismPyTorch-27B`** (Wave 60) is a 100% Apache-2.0 **PyTorch 2.x Deep Learning Systems Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismPyTorch-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismPyTorch-Hard-Corpus). Every solution is live-executed and verified with **PyTorch 2.x CPU forward + autograd backward checks** (exact tensor shapes, dtype/device preservation, numerical stability, `torch.allclose` against naive reference implementations, and finite non-NaN gradients) across visible and withheld adversarial hidden test suites.

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-PyTorch Pass@1 (Visible + Hidden Forward & Autograd):** `48.40%` -> **`50.60%`** (**`+2.20 pts`**)
- **Visible Pass Rate:** `65.8%` -> **`68.2%`**
- **Hidden Pass Rate:** `48.4%` -> **`50.6%`**
- **Average Output Tokens:** `987.9` -> **`960.3`** (**`+2.8%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-PyTorch Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **59.40%** | 98.0% | 81.4% | 59.4% | 1181.4 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **53.00%** | 99.0% | 79.0% | 53.0% | 1046.8 |
| **`flintglass/PrismPyTorch-27B` (27B Dense)** | **50.60%** | 77.8% | 68.2% | 50.6% | 960.3 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **48.40%** | 77.4% | 65.8% | 48.4% | 987.9 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **39.80%** | 59.4% | 51.8% | 39.8% | 1784.3 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **39.20%** | 76.2% | 58.8% | 39.2% | 1436.8 |
| Qwen3.6-35B-A3B (`qwen/qwen3.5-35b-a3b`) | **29.80%** | 67.2% | 46.6% | 29.8% | 1530.1 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismPyTorch-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with PyTorch 2.x CPU forward + autograd harnesses).
- **Synthetic Disclosure:** Benchmarks self-contained pure-PyTorch in-memory modules and tensor algorithms without custom CUDA/Triton C++ extensions or disk I/O.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismPyTorch-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismPyTorch-27B-GGUF:Q4_K_M
```

## File
- `PrismPyTorch-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
