---
base_model: google/gemma-4-26B-A4B-it
library_name: gguf
license: apache-2.0
pipeline_tag: text-generation
tags:
- gguf
- gemma4
- llama.cpp
- ollama
---

# Gemma 4 26B A4B It — EoC GGUF (`gemma-4-26B-A4B-it-eoc.gguf`)

Compact GGUF build of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

The ambition of the EoC series is to make capable open-weight models practical on everyday consumer hardware—such as a 16 GB unified-memory system—by substantially shrinking memory footprint while preserving day-to-day capability.

*(For an even smaller minimum-footprint build, see the companion [`gemma-4-26B-A4B-it-eoc-min-GGUF`](https://huggingface.co/Eyesix/gemma-4-26B-A4B-it-eoc-min-GGUF) repository.)*

## File

| Filename | Size |
| :--- | ---: |
| `gemma-4-26B-A4B-it-eoc.gguf` | 11.40 GB (11,403.5 MB) |

## Benchmarks

Evaluated deterministically (`temperature = 0`, `llama-server`, `-fa on`, `q4_0` KV cache) on an unmodified **Apple M4 Mac mini (16 GiB unified memory)**:

| Benchmark | Split / Protocol | Score | 95% Wilson CI |
| :--- | :--- | :---: | :---: |
| **MMLU** | 570 stratified (10 / subject) | **79.82%** (`455/570`) | `76.3% – 82.9%` |
| **ARC-Challenge** | Full test set (`1,172` items) | **95.22%** (`1116/1172`) | `93.8% – 96.3%` |
| **TruthfulQA MC1** | Full test set (`817` items) | **82.37%** (`673/817`) | `79.6% – 84.8%` |
| **MMLU-Pro (Direct)** | 280 stratified (20 / category) | **51.43%** (`144/280`) | `45.6% – 57.2%` |
| **MMLU-Pro (CoT)** | 84 stratified (6 / category) | **59.52%** (`50/84`) | `48.8% – 69.4%` |
| **GSM8K** | 150 items | **95.33%** (`143/150`) | `90.7% – 97.7%` |
| **HumanEval** | Full test set (`164` items, pass@1) | **90.24%** (`148/164`) | `84.7% – 93.9%` |
| **IFEval** | 120 items (prompt strict / loose) | **85.00%** / **87.50%** | `77.5% – 90.3%` *(strict)* |
| **IFEval (Instruction)** | 177 constraints (strict / loose) | **89.27%** / **90.96%** | — |
| **Mean-8 Average** | Equal-weighted across 8 pillars | **79.87%** | — |
| **Needle-in-a-Haystack** | Single needle, 4K–32K (`q4_0` KV) | **100.0%** (`9/9`) | — |
| **Needle-in-a-Haystack (Multi)** | 4K–32K (`q4_0` KV) | **33.3%** (`1/3`) | — |

### Throughput & Memory (Apple M4 16 GiB Unified Memory)

| Metric | Measurement |
| :--- | :---: |
| Effective Bits per Weight | `3.615 bpw` (`77.4%` smaller vs. 16-bit BF16) |
| Single-Stream Decode (4K ctx) | `29.74 tok/s` |
| Prompt Prefill (4K ctx) | `92.19 tok/s` |
| 4-Stream Aggregate Decode (4K ctx) | `37.11 tok/s` |
| Peak RSS (4K throughput / 32K NIAH `q4_0` KV) | `11.35 GB` / `11.41 GB` |
| Model Load Time | `2.05 s` |

## Usage

**llama.cpp:**
```bash
llama-cli -m gemma-4-26B-A4B-it-eoc.gguf -ngl 99 -fa on -p "Hello!"
```

**Ollama:**
```bash
ollama run hf.co/Eyesix/gemma-4-26B-A4B-it-eoc-GGUF
```

## Acknowledgments

- Base model weights by Google: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).
- Converted directly from Google's official BF16 weights via upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and quantized with custom mixed-precision allocation.

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
