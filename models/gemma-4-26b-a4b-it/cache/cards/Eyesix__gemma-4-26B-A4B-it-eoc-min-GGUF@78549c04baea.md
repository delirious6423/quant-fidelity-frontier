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

# Gemma 4 26B A4B It — EoC-Min GGUF (`gemma-4-26B-A4B-it-eoc-min.gguf`)

> **What's new in this build:** Built from scratch on Google's official BF16 weights with a proprietary post-compression preservation step—no third-party conversions, and no compromises where aggressive quantization normally falls apart. **The short version: 26B-class performance packed into 8.3 GB—matching quants over 2 GB larger (and outright beating them on math), running faster, and sipping less memory.**

Compact GGUF build of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

The ambition of the EoC-Min series is to push open-weight compression to the smallest viable memory footprint where coherent multi-domain generation still holds together on constrained local hardware.

*(For the balanced default build in this series, see the companion [`gemma-4-26B-A4B-it-eoc-GGUF`](https://huggingface.co/Eyesix/gemma-4-26B-A4B-it-eoc-GGUF) repository.)*

## File

| Filename | Size |
| :--- | ---: |
| `gemma-4-26B-A4B-it-eoc-min.gguf` | 8.32 GB (8,324.9 MB) |

## Benchmarks

Evaluated deterministically (`temperature = 0`, `llama-server`, `-fa on`, `q8_0` KV cache) on an unmodified **Apple M4 Mac mini (16 GiB unified memory)**:

| Benchmark | Split / Protocol | Score | 95% Wilson CI |
| :--- | :--- | :---: | :---: |
| **MMLU** | 570 stratified (10 / subject) | **78.42%** (`447/570`) | `74.9% – 81.6%` |
| **ARC-Challenge** | Full test set (`1,172` items) | **93.86%** (`1100/1172`) | `92.3% – 95.1%` |
| **TruthfulQA MC1** | Full test set (`817` items) | **75.52%** (`617/817`) | `72.5% – 78.3%` |
| **MMLU-Pro (Direct)** | 280 stratified (20 / category) | **49.29%** (`138/280`) | `43.5% – 55.1%` |
| **MMLU-Pro (CoT)** | 84 stratified (6 / category) | **53.57%** (`45/84`) | `43.0% – 63.9%` |
| **GSM8K** | 150 items | **96.67%** (`145/150`) | `92.4% – 98.6%` |
| **HumanEval** | Full test set (`164` items, pass@1) | **89.02%** (`146/164`) | `83.3% – 92.9%` |
| **IFEval** | 120 items (prompt strict / loose) | **84.17%** / **87.50%** | `76.6% – 89.6%` *(strict)* |
| **IFEval (Instruction)** | 177 constraints (strict / loose) | **88.70%** / **90.96%** | — |
| **Mean-8 Average** | Equal-weighted across 8 pillars | **77.56%** | — |
| **Needle-in-a-Haystack** | Single needle, 4K–32K (`q8_0` KV) | **100.0%** (`9/9`) | — |

### Throughput & Memory (Apple M4 16 GiB Unified Memory)

| Metric | Measurement |
| :--- | :---: |
| Effective Bits per Weight | `2.639 bpw` (`83.5%` smaller vs. 16-bit BF16) |
| Single-Stream Decode (4K ctx) | `32.65 tok/s` |
| Prompt Prefill (4K ctx) | `96.73 tok/s` |
| 4-Stream Aggregate Decode (4K ctx) | `50.43 tok/s` |
| Peak RSS (4K throughput / 32K NIAH `q8_0` KV) | `9.02 GB` / `8.94 GB` |
| Model Load Time | `1.24 s` |

## Usage

**llama.cpp:**
```bash
llama-cli -m gemma-4-26B-A4B-it-eoc-min.gguf -ngl 99 -fa on -p "Hello!"
```

**Ollama:**
```bash
ollama run hf.co/Eyesix/gemma-4-26B-A4B-it-eoc-min-GGUF
```

## Acknowledgments

- Base model weights by Google: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).
- Converted directly from Google's official BF16 weights via upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and quantized with custom mixed-precision allocation.

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
