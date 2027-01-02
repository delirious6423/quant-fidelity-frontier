---
pipeline_tag: text-generation
license: gemma
base_model: google/gemma-4-26B-A4B-it
tags:
- gguf
- llama.cpp
- quantized
- gemma4
- moe
---

# Gemma-4-26B-A4B-it — 7.51 GiB Ultra-Compact GGUF

An ultra-compact **7.51 GiB (2.35 bpw)** GGUF quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) designed to run in **100% stock `llama.cpp`** (no custom kernels, no forks) on 12–16 GB Apple Silicon Macs and 12 GB GPUs.

![Pareto Frontier](pareto_gemma4_26b.svg)

## Official QuantMark 10-Domain Benchmarks (`fast_core`, 72,877 tokens)

| Model | Format | Size | Macro KL ↓ | Fidelity ↑ | Top-1 ↑ |
|---|---|---:|---:|---:|---:|
| **Ours (`Gemma-4-26B-A4B-it-7.5G.gguf`)** | **Stock GGUF** | **7.51 GiB** | **0.3150** | **72.98%** | **79.09%** |
| [Ours (`8.2G`)](https://huggingface.co/nabshah/Gemma-4-26B-A4B-it-GGUF-8.2G) | Stock GGUF | 8.23 GiB | 0.2548 | 77.50% | 81.17% |
| [Ours (`8.8G`)](https://huggingface.co/nabshah/Gemma-4-26B-A4B-it-GGUF-8.8G-MCKP-QAD) | Stock GGUF | 8.81 GiB | 0.2392 | 78.73% | — |
| Bartowski `IQ2_XXS` | Stock GGUF | 8.98 GiB | 0.3731 | 68.86% | — |
| Unsloth `UD-IQ2_XXS` | Stock GGUF | 9.23 GiB | 0.2028 | 81.65% | — |

- **1.47 GiB smaller** and **16% lower KL** than standard `IQ2_XXS` (`8.98 GiB`).
- Domain highlights: `agentic` **87.83%**, `reasoning` **84.67%** (`90.0%` Top-1).
- Throughput: **252.9 tok/s** on H100 (`llama-server`).

## Quickstart (`llama.cpp`)

```bash
llama-server -hf nabshah/Gemma-4-26B-A4B-it-GGUF-7.5G -ngl 99 -c 8192 --port 8080
```
