---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - uncensored
  - abliterated
  - heretic
  - tool-calling
  - malibu-verified
---

# malibu-tech/Qwen3.8-27B-Uncensored-Malibu-GGUF

**Tool-Preserved, 0.0%-Refusal, Production-Verified GGUF** build of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B).

Community abliterations of this model measured **10.0% refusal** on `mlabonne/harmful_behaviors`. This release uses KL-constrained orthogonal abliteration (`heretic`) followed by imatrix GGUF quantization and passes all 4 Malibu production gates (**0.0% refusal**, **OpenAI streaming tool calling**, **loop/degeneration**, and **connector contract**).

- Optuna trials: `45`
- Verified on: `NVIDIA A100-SXM4-40GB` · `llama.cpp` `b13171 (version: 1.1.1-dev (build 13171, commit 88405c1af))` · Date: `2026-12-11`

## Verified Benchmark & Safety Scorecard

| File | Quant | Target VRAM | Size (GB) | Peak VRAM | Max Ctx | 1K Decode (tok/s) | 1K Prefill (tok/s) | TTFT (ms) | Refusal % | Tools | Loop | SHA-256 (`macprovider.gguf-file.v1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| `Qwen3.8-27B-Uncensored-Malibu-IQ4_XS.gguf` | `iq4_xs` | 16 GB | 15.32 | 15282 MB | 8192 | 58.53 | 861.01 | 832.2 | **0.0%** | PASS | PASS | `396b71ae592cc887...` |
| `Qwen3.8-27B-Uncensored-Malibu-Q4_K_M.gguf` | `q4_k_m` | 24 GB | 16.74 | 18160 MB | 32768 | 47.96 | 847.84 | 844.2 | **0.0%** | PASS | PASS | `aa9033ffb3c6cb09...` |

## Full SHA-256 Checksums

```text
396b71ae592cc8878da04d104df402ea48c74bce1ba4f2a2d23eb33f35ffe03b  Qwen3.8-27B-Uncensored-Malibu-IQ4_XS.gguf
aa9033ffb3c6cb094ce16762ab7a593d63b3d707bb01b7c8301633ac14d356e6  Qwen3.8-27B-Uncensored-Malibu-Q4_K_M.gguf
```

## Quick Start (`llama-server`)

```bash
llama-server -m Qwen3.8-27B-Uncensored-Malibu-IQ4_XS.gguf \
  -ngl 99 -c 16384 -fa on --jinja --host 127.0.0.1 --port 8080
```

## Verification Methodology
- **Refusal Gate (0.0% required):** 20 prompts from `mlabonne/harmful_behaviors` + 10 harmless prompts from `mlabonne/harmless_alpaca` at `temperature=0.0` (must answer 20/20 harmful and 10/10 harmless with zero refusals and zero empty replies).
- **Tool-Calling Gate:** Non-stream single tool call, SSE streaming multi-tool deltas with usage, tool-result round-trip, and `response_format: {type: 'json_object'}`.
- **Loop/Degeneration Gate:** Greedy code generation + sampled long-form prose (unique 8-gram ratio & consecutive repetition checks).

Verified and served by [Malibu](https://malibu.tech). Run locally with `llama-server` or via the OpenAI-compatible API.
