---
base_model: google/gemma-4-26B-A4B-it
license: apache-2.0
tags:
  - gguf
  - llama.cpp
  - ternary
  - q2_0
  - hadamard
  - gemma4
---

# Gemma-4-26B-A4B-it Ternary Q2_0 (Hadamard-64, GGUF)

Upstream `llama.cpp`-compatible Hadamard-folded ternary (`Q2_0`) GGUF of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), published as a reproducible test artifact for `ggml-org/llama.cpp` `prism.hadamard` support on `gemma4`.

## Quantization Details
- **Routed Experts (`22.84B` params, `87.2%`):** 1.58-bit ternary (`GGML_TYPE_Q2_0`, `QK2_0=64`) in an orthonormal Walsh-Hadamard basis (`prism.hadamard` v1, `block_size=64`, `sign_mode=identity`), calibrated via Hadamard-64 OBS-GPTQ + surgical KL-QAT.
- **Core / Attention / Routers / Embeddings:** Preserved at full precision (`BF16`).
- **File size:** ~10.8 GB (`Q2_0` routed experts + `BF16` core).

## Verification (`llama.cpp` with `LLM_ARCH_GEMMA4` enabled in `prism.hadamard`)
- Tested on NVIDIA RTX 3090 (24 GiB, CUDA):
  - `pp512`: `~4,194 t/s`
  - `tg128`: `~115.5 t/s`
  - Public benchmarks (deterministic): `96%` ARC-Challenge, `90%` GSM8K, `78.3%` MMLU-Pro STEM, `94%` HumanEval.
