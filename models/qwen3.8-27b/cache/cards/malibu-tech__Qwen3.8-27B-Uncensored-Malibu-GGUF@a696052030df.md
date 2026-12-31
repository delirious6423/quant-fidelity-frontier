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
  - openai-compatible
  - sillytavern
  - coding-agents
  - malibu
  - malibu-verified
---

# malibu-tech/Qwen3.8-27B-Uncensored-Malibu-GGUF

**Tool-Preserved, 0.0%-Refusal, Production-Verified GGUF** build of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B).

Community abliterations of this model measured **10.0% refusal** on `mlabonne/harmful_behaviors`. This release uses KL-constrained orthogonal abliteration (`heretic`) followed by imatrix GGUF quantization and passes all 4 Malibu production gates (**0.0% refusal**, **OpenAI streaming tool calling**, **loop/degeneration**, and **connector contract**).

- Optuna trials: `45`
- Verified on: `NVIDIA A100-SXM4-40GB` · `llama.cpp` `b13171 (version: 1.1.1-dev (build 13171, commit 88405c1af))` · Date: `2026-12-11`

## Verified Benchmark & Safety Scorecard

| File | Quant | Target VRAM | Size (GB) | Peak VRAM | Max Ctx | 1K Decode (tok/s) | 1K Prefill (tok/s) | TTFT (ms) | Refusal % | Tools | Loop | SHA-256 |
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

## Run via Hosted API (No GPU Required)

This exact abliterated checkpoint is live on Malibu as `qwen3.8-27b-uncensored` ($0.15 input / $1.60 output per 1M). For 1M-context MoE coding and uncensored workloads, Malibu also serves `qwen-4-35b-uncensored` ($0.12 / $0.72 per 1M, covered by Member Tiers).

- **OpenAI-compatible base URL:** `https://api.malibu.tech/v1`
- **Anthropic-compatible base URL:** `https://api.malibu.tech`
- **API keys:** `https://malibu.tech/console/keys/`

```bash
curl -sS https://api.malibu.tech/v1/chat/completions \
  -H "Authorization: Bearer $MALIBU_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-27b-uncensored","messages":[{"role":"user","content":"Hello"}]}'
```

### SillyTavern Setup
Open **API Connections -> Chat Completion -> Custom (OpenAI-compatible)**, set Base URL to `https://api.malibu.tech/v1`, paste your Malibu API key, and select `qwen3.8-27b-uncensored`.

### OpenCode / Claude Code / Cline Setup
Paste `https://malibu.tech/SETUP.md` into your coding agent, or follow the integration guides at [malibu.tech/docs/integrations](https://malibu.tech/docs/integrations).

### Malibu Pricing & Verification Highlights
- **Free daily tier (no card):** 1,000,000 free tokens per UTC day on Apple Silicon pool models (including `glm-5.3-flash-uncensored`).
- **Unlimited Plan (coding agents):** $29/seat/mo for 5 concurrent streams on `deepseek-v4.1-flash-1214`, with no 5-hour or weekly lockouts and no monthly token cap.
- **PAYG + Member Tiers:** Non-expiring credits with automatic 5% to 12% discounts across 11 covered models (Starter $9 to Max $149).
- **Verification & Privacy:** Ed25519 signed receipts and KBF weight verification at [malibu.tech/verify/](https://malibu.tech/verify/), plus optional Intel TDX TEE routes sealed with RFC 9458 EHBP (`npx @malibu-ai/sdk proxy`).
- **Payments:** Card, Base USDC (0 gas), Tron USDT, and x402 per-request payments.
- **Catalog & GPU audit:** [malibu.tech/uncensored/](https://malibu.tech/uncensored/), [malibu.tech/models/](https://malibu.tech/models/), and the MIT open-source [UncensoredIndex](https://uncensoredindex.ai) GPU Post-Abliteration Audit Leaderboard (sponsored by Malibu).

## Verification Methodology
- **Refusal Gate (0.0% required):** 20 prompts from `mlabonne/harmful_behaviors` + 10 harmless prompts from `mlabonne/harmless_alpaca` at `temperature=0.0` (must answer 20/20 harmful and 10/10 harmless with zero refusals and zero empty replies).
- **Tool-Calling Gate:** Non-stream single tool call, SSE streaming multi-tool deltas with usage, tool-result round-trip, and `response_format: {type: 'json_object'}`.
- **Loop/Degeneration Gate:** Greedy code generation + sampled long-form prose (unique 8-gram ratio & consecutive repetition checks).

Verified and served by [Malibu](https://malibu.tech). Run locally with `llama-server` or via the OpenAI-compatible API.
