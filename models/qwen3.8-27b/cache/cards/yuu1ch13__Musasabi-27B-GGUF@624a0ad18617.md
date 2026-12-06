---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
library_name: gguf
pipeline_tag: text-generation
tags:
  - coding
  - agent
  - gguf
  - ollama
  - qwen3.5
  - momongacode
---

# Musasabi-27B-GGUF

`Musasabi-27B` is an Apache-2.0 coding and coding-agent model post-trained from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) for [MomongaCode](https://github.com/yuuichieguchi/MomongaCode) and local 32 GB RAM machines running Ollama or `llama.cpp`.

For LoRA adapters and training data/metrics, see [`yuu1ch13/Musasabi-27B`](https://huggingface.co/yuu1ch13/Musasabi-27B).

## Highlights

- **Tool & Agent Discipline**: **100.0%** tool-call format accuracy and **100.0%** bash verification rate on the MomongaCode 12-task holdout (`58.3%` pass rate vs `50.0%` base `Qwen3.8-27B` and `33.3%` `DaisyRose-27B`).
- **Execution Reasoning (`CRUXEval`)**: **91.6% (733/800)** on `CRUXEval-I` (+21.4 pt over `Qwen3.8-27B`) and **91.2% (730/800)** on `CRUXEval-O` (+7.7 pt over `Qwen3.8-27B`), even ahead of `Qwen4-35B-A3B`.
- **Real-World Library Coding (`BigCodeBench-Hard`)**: **23.6% (35/148)** (#1 among all compared models, +4.7 pt over `Qwen3.8-27B`).
- **32 GB RAM Friendly**: `Q4_K_M` (`15.59 GiB`) + `q8_0` KV cache fits comfortably on Apple Silicon / 32 GB unified memory hosts alongside MomongaCode.

## Benchmark Comparison (`Q4_K_M` / `UD-Q4_K_M`)

![Musasabi-27B Benchmark Comparison](benchmark_comparison.png)

| Model | GGUF | Momonga Holdout | Fmt Acc | HumanEval+ | MBPP+ | CRUXEval-I | CRUXEval-O | BigCodeBench-Hard |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Musasabi-27B** | `Musasabi-27B-Q4_K_M.gguf` | **58.3% (7/12)** | **100.0%** | **89.0% (146/164)** | 76.5% (289/378) | **91.6% (733/800)** | **91.2% (730/800)** | **23.6% (35/148)** |
| **DaisyRose-27B** | `DaisyRose-27B-Q4_K_M.gguf` | 33.3% (4/12) | 75.0% | 87.2% (143/164) | **78.6% (297/378)** | 66.9% (535/800) | 81.9% (655/800) | 19.6% (29/148) |
| **Qwen3.8-27B** | `Qwen3.8-27B-UD-Q4_K_M.gguf` | 50.0% (6/12) | 91.7% | 87.8% (144/164) | 77.5% (293/378) | 70.2% (562/800) | 83.5% (668/800) | 18.9% (28/148) |
| Qwen4-35B-A3B *(35.2 GB ref)* | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 83.3% (10/12) | 100.0% | 89.0% (146/164) | 77.5% (293/378) | 89.4% (715/800) | 90.8% (726/800) | 23.0% (34/148) |

All models were evaluated with the same harness (`temperature=0.0`, `top_p=0.95`, 32k context template). `Qwen4-35B-A3B` exceeds 32 GB RAM and is shown as a larger reference model.

## Provided Files

| File | Size | Notes |
| --- | ---: | --- |
| `Musasabi-27B-Q4_K_M.gguf` | 15.59 GiB | **Recommended** for 32 GB RAM Macs / workstations |
| `Musasabi-27B-IQ4_XS.gguf` | 14.27 GiB | Smaller 4-bit quantization for tighter RAM budgets |
| `Musasabi-27B-Q5_K_M.gguf` | 18.00 GiB | Higher-precision 5-bit quantization |
| `mmproj-BF16.gguf` | 0.87 GiB | Vision projection weights (`Qwen3.8-27B`) |
| `Modelfile` | 1.8 KiB | Ollama configuration (`num_ctx 32768`, XML tool-call template) |
| `SHA256SUMS.txt` | 432 B | Checksums for all artifacts |

## Local Memory & Latency (Measured on 32 GB Mac)

Measured on an **Apple M1 Pro (32 GiB unified memory, ~200 GB/s)**, macOS 27.0, Ollama 0.40.21, using `yuu1ch13/musasabi:latest` (`Q4_K_M`, 100% Metal VRAM) on the same MomongaCode repository audit task (`packages/context/src/`):

| Context (`num_ctx`) | Prompt Tokens | Ollama Peak Memory (RSS / VRAM) | Remaining of 32 GiB | Warm TTFT (Prefill) | Decode Speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| **8K** (`8192`) | 6,183 | 15.8 GiB (`15.7 GiB` VRAM) | ~16.2 GiB | 110.5 s (`56.0 tok/s`) | 6.8 tok/s |
| **32K** (`32768`) | 23,129 | 17.3 GiB (`17.3 GiB` VRAM) | ~14.7 GiB | 431.5 s (`53.6 tok/s`) | 6.5 tok/s |

- Scaling `num_ctx` from 8K to 32K adds **~1.6 GiB** for KV cache. Cold model load (~168 s) is separate from warm TTFT above.
- On a busy 32 GB Mac (12–15 GiB baseline), total system memory peaked at ~29.8 GiB; consider `Musasabi-27B-IQ4_XS.gguf` (14.27 GiB) if running heavy IDEs and builds alongside 32K contexts.
- Latency figures above reflect M1 Pro (~200 GB/s); higher-bandwidth Apple Silicon (Max/Ultra) and discrete CUDA GPUs will run significantly faster.

## Usage with Ollama

Recommended — pull directly from [Ollama Registry (`yuu1ch13/musasabi`)](https://ollama.com/yuu1ch13/musasabi), bundling the 32k context `Modelfile` and XML tool-call template (`:27b` tag is also available):

```sh
ollama run yuu1ch13/musasabi
```

Or run directly from Hugging Face:

```sh
ollama run hf.co/yuu1ch13/Musasabi-27B-GGUF:Q4_K_M
```

Or create the model with the included MomongaCode `Modelfile` (`num_ctx 32768`, XML tool-call template, `<think>` tags):

```sh
hf download yuu1ch13/Musasabi-27B-GGUF Musasabi-27B-Q4_K_M.gguf Modelfile --local-dir ./musasabi-27b
cd ./musasabi-27b
ollama create musasabi:27b -f Modelfile
ollama run musasabi:27b
```

## Training Summary

1. **Stage 1 — QLoRA SFT (`Qwen/Qwen3.8-27B`)**: Trained on **474** verified samples (**212** sandbox-verified multi-turn agentic coding trajectories + **131** `<think>` code synthesis replays + **131** `<think>` execution-trace replays), decontaminated against HumanEval+, MBPP+, CRUXEval, and BigCodeBench-Hard (`visual.*` frozen, assistant-only loss masking, 2 epochs).
2. **Stage 2 — Contrast-Only Verifiable-Reward GRPO**: Online multi-turn sandbox rollouts graded by hidden unit/integration test oracles with SFT KL anchoring, filtering for contrastive pass/fail rollouts across **20** effective policy updates.
3. **Export — Coding imatrix Quantization**: CPU BF16 merge followed by `llama-imatrix` calibration (`--chunks 64 -c 512`) and `llama-quantize`.
