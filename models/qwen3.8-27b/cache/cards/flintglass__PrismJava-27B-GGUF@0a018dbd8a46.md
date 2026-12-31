---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- java
- java21
- openjdk
- jvm
- compiler-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismJava-Hard-Corpus
---

# Flintglass `PrismJava-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 58)

> **PEFT LoRA Adapter:** [`flintglass/PrismJava-27B`](https://huggingface.co/flintglass/PrismJava-27B)

## Overview

**`flintglass/PrismJava-27B`** (Wave 58) is a 100% Apache-2.0 modern **Java 21 (OpenJDK 21) Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismJava-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismJava-Hard-Corpus). Every solution is compiled and executed live via official OpenJDK 21 **`javac --release 21 -Xlint:all -Werror`** + **`java -ea`** across visible and withheld adversarial hidden test harnesses.

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Java 21 (`-Xlint:all -Werror` + `java -ea`) Pass@1:** `39.60%` -> **`55.40%`** (**`+15.80 pts`**)
- **Zero-Warning Compile Rate:** `65.6%` -> **`86.2%`**
- **Visible / Hidden Pass Rate:** `59.2% / 39.6%` -> **`79.6% / 55.4%`**
- **Average Output Tokens:** `895.7` -> **`728.0`** (**`+18.7%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`).

| Model | All-Java 21 Pass@1 | Zero-Warn Compile | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismJava-27B` (27B Dense)** | **55.40%** | 86.2% | 79.6% | 55.4% | 728.0 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **55.40%** | 79.0% | 76.8% | 55.4% | 947.7 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **39.60%** | 65.6% | 59.2% | 39.6% | 895.7 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **35.00%** | 73.4% | 60.8% | 35.0% | 954.7 |
| Qwen3.8-27B (`qwen/qwen3.5-27b`) | **32.80%** | 53.4% | 46.0% | 32.8% | 1137.4 |
| Qwen3.6-35B-A3B (`qwen/qwen3.5-35b-a3b`) | **27.20%** | 48.6% | 39.4% | 27.2% | 1208.3 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **25.20%** | 43.8% | 41.6% | 25.2% | 1792.7 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismJava-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with OpenJDK 21 `javac --release 21 -Xlint:all -Werror` + `java -ea`).
- **Synthetic Disclosure:** Benchmarks self-contained Java 21 standard-library classes (records, sealed interfaces, pattern matching, streams, `java.util.concurrent`, `java.time`); Maven/Gradle multi-module builds and third-party frameworks (Spring, Netty) are outside the evaluated distribution.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismJava-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismJava-27B-GGUF:Q4_K_M
```

## File
- `PrismJava-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
