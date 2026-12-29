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

Compact GGUF build of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it).

The ambition of the EoC-Min series is to push open-weight compression to the smallest viable memory footprint where coherent multi-domain generation still holds together on constrained local hardware.

*(For the balanced default build in this series, see the companion [`gemma-4-26B-A4B-it-eoc-GGUF`](https://huggingface.co/Eyesix/gemma-4-26B-A4B-it-eoc-GGUF) repository.)*

## File

| Filename | Size |
| :--- | ---: |
| `gemma-4-26B-A4B-it-eoc-min.gguf` | 8.23 GB (8,229.1 MB) |

## Benchmarks

Evaluated deterministically (`temperature = 0`, `llama-server`, `-fa on`, `q8_0` KV cache) on an unmodified **Apple M4 Mac mini (16 GiB unified memory)**:

| Benchmark | Split / Protocol | Score | 95% Wilson CI |
| :--- | :--- | :---: | :---: |
| **MMLU** | 570 stratified (10 / subject) | **59.82%** (`341/570`) | `55.8% – 63.8%` |
| **ARC-Challenge** | Full test set (`1,172` items) | **84.30%** (`988/1,172`) | `82.1% – 86.3%` |
| **TruthfulQA MC1** | Full test set (`817` items) | **65.73%** (`537/817`) | `62.4% – 68.9%` |
| **MMLU-Pro (Direct)** | 280 stratified (20 / category) | **39.64%** (`111/280`) | `34.1% – 45.5%` |
| **MMLU-Pro (CoT)** | 84 stratified (6 / category) | **44.05%** (`37/84`) | `33.9% – 54.7%` |
| **GSM8K** | 150 items | **62.67%** (`94/150`) | `54.7% – 70.0%` |
| **HumanEval** | Full test set (`164` items, pass@1) | **38.41%** (`63/164`) | `31.3% – 46.0%` |
| **IFEval** | 120 items (prompt strict / loose) | **77.50%** / **81.67%** | `69.2% – 84.1%` *(strict)* |
| **IFEval (Instruction)** | 177 constraints (strict / loose) | **83.05%** / **85.88%** | — |
| **Needle-in-a-Haystack** | Single needle, 4K–32K (`q8_0` KV) | **100.0%** (`9/9`) | — |

### Throughput & Memory (Apple M4 16 GiB Unified Memory)

| Metric | Measurement |
| :--- | :---: |
| Effective Bits per Weight | `2.609 bpw` (`84.1%` smaller than `51.64 GB` BF16) |
| Single-Stream Decode (4K ctx) | `37.80 tok/s` |
| Prompt Prefill (4K ctx) | `100.32 tok/s` |
| 4-Stream Aggregate Decode (4K ctx) | `51.86 tok/s` |
| Peak RSS (4K throughput / 32K NIAH `q8_0` KV) | `8.93 GB` / `8.88 GB` |
| Model Load Time | `1.22 s` |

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
- Derived via Unsloth's Apache-2.0 BF16 GGUF conversion and importance matrix calibration data from [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), quantized with custom per-layer mixed-precision allocation.

## License

Derived from Google's `google/gemma-4-26B-A4B-it` and redistributed under the original [Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license) / Apache-2.0 metadata.
