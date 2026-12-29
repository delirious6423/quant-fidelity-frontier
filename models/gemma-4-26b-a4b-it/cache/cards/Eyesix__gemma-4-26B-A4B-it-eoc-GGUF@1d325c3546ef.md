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
| `gemma-4-26B-A4B-it-eoc.gguf` | 10.70 GB (10,699.3 MB) |

## Benchmarks

Evaluated deterministically (`temperature = 0`, `llama-server`, `-fa on`, `q8_0` KV cache) on an unmodified **Apple M4 Mac mini (16 GiB unified memory)**:

| Benchmark | Split / Protocol | Score | 95% Wilson CI |
| :--- | :--- | :---: | :---: |
| **MMLU** | 570 stratified (10 / subject) | **77.37%** (`441/570`) | `73.8% – 80.6%` |
| **ARC-Challenge** | Full test set (`1,172` items) | **95.22%** (`1,116/1,172`) | `93.9% – 96.3%` |
| **TruthfulQA MC1** | Full test set (`817` items) | **79.31%** (`648/817`) | `76.4% – 82.0%` |
| **MMLU-Pro (Direct)** | 280 stratified (20 / category) | **47.86%** (`134/280`) | `42.1% – 53.7%` |
| **MMLU-Pro (CoT)** | 84 stratified (6 / category) | **59.52%** (`50/84`) | `48.8% – 69.4%` |
| **GSM8K** | 150 items | **94.67%** (`142/150`) | `89.8% – 97.3%` |
| **HumanEval** | Full test set (`164` items, pass@1) | **90.24%** (`148/164`) | `84.7% – 93.9%` |
| **IFEval** | 120 items (prompt strict / loose) | **85.00%** / **86.67%** | `77.5% – 90.3%` *(strict)* |
| **IFEval (Instruction)** | 177 constraints (strict / loose) | **89.27%** / **90.40%** | — |
| **Needle-in-a-Haystack** | Single needle, 2K–32K (`q8_0` KV) | **100.0%** (`25/25`) | — |

### Throughput & Memory (Apple M4 16 GiB Unified Memory)

| Metric | Measurement |
| :--- | :---: |
| Effective Bits per Weight | `3.392 bpw` (`79.3%` smaller than `51.64 GB` BF16) |
| Single-Stream Decode (4K ctx) | `30.13 tok/s` |
| Prompt Prefill (4K ctx) | `81.29 tok/s` |
| 4-Stream Aggregate Decode (4K ctx) | `38.31 tok/s` |
| Peak RSS (4K throughput / 32K NIAH `q8_0` KV) | `11.19 GB` / `11.11 GB` |
| Model Load Time | `1.65 s` |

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
- Derived via Unsloth's Apache-2.0 BF16 GGUF conversion and importance matrix calibration data (augmented with custom embedding importance weights) from [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), quantized with custom per-layer mixed-precision allocation.

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
