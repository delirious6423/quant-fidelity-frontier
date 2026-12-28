---
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
quantized_by: superbolt-labs
license: apache-2.0
pipeline_tag: text-generation
library_name: gguf
tags:
- gguf
- llama.cpp
- superbolt-dynamic
- self-calibrated
- model-xray
- kld-verified
- qwen3.8-27b
---

<!-- CHART:BANNER -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/banner_dark.png">
  <img alt="Qwen3.8-27B — SuperBolt GGUF" src="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/banner.png" width="100%">
</picture>

<!-- CHART:BARS -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/plots/Qwen3.8-27B-benchmarks_bars_dark.png">
  <img alt="Qwen3.8-27B — Base model vs SuperBolt GGUF" src="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/plots/Qwen3.8-27B-benchmarks_bars.png" width="100%">
</picture>

<!-- CHART:XRAY -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/plots/Qwen3.8-27B-xray_fingerprint_dark.png">
  <img alt="Qwen3.8-27B — Model X-Ray Layer Sensitivity Profile" src="https://huggingface.co/superbolt-labs/Qwen3.8-27B-GGUF/resolve/main/assets/plots/Qwen3.8-27B-xray_fingerprint.png" width="100%">
</picture>

Non-uniform, sensitivity-guided GGUF quantizations of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Dense, 64 layers), produced with Model X-Ray sensitivity profiling and on-policy self-calibration.

Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · Format: GGUF · Verified tiers: 4 Platinum, 2 Gold · Calibration: 120-chunk GPU imatrix · License: apache-2.0

## Overview

This repository provides SuperBolt `GGUF` builds of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Dynamic non-uniform GGUFs for Basalt, llama.cpp, ik_llama.cpp, Ollama, LM Studio, vLLM & SGLang). Rather than compressing every tensor uniformly, each build allocates precision per tensor according to static and forward-hook Model X-Ray profiling (665 weight tensors scanned, 32 high-kurtosis outliers identified) combined with an on-policy self-calibrated importance matrix (120 GPU chunks).

> Precision allocation elevates critical tensors (`token_embd` / Engram tables preserved in BF16, high-sensitivity blocks promoted by one tier, speculative MTP blocks locked at or above `Q4_K`) while compressing bulk feed-forward and expert projections.

| Stage | Method |
|---|---|
| Model X-Ray | Scans 665 2D weight tensors (32 outliers flagged), promotes sensitive layers `[0, 1, 3, 21, 50, 51, 54, 58, 59, 63]` by +1 precision tier, and guards MTP blocks `[64]`. |
| On-Policy Self-Calibration | Combines authentic model rollouts with a SHA-256 disjoint multi-domain corpus to compute a 120-chunk GPU importance matrix without calibration drift. |
| 5-Domain KLD Verification | Measures forward KL divergence and Top-1 agreement against native BF16 reference logits across 8 chunks in each of five disjoint domains (`coding`, `chat`, `long_context`, `math`, `tool_use`). |

## Model X-Ray Structural Protections

- **Promoted High-Sensitivity Blocks (+1 precision tier):** `[0, 1, 3, 21, 50, 51, 54, 58, 59, 63]`
- **Speculative MTP / NextN Blocks Locked (`>= Q4_K`):** `[64]`
- **Precision Anchors:** `token_embd` kept at `BF16`, sensitive attention/state projections elevated dynamically via `665` scanned tensors (`32` outlier tensors profiled).

## Quantization Matrix

| Variant | Size | Coding KLD | Chat KLD | Long Ctx KLD | Math KLD | Tool KLD | Mean KLD | Top-1 | Avail KV (24G / 32G · Q8_0) | Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `SB-Q8_0` | 28.16 GiB | 0.0068 | 0.0009 | 0.0006 | 0.0144 | 0.0022 | 0.00496 | 99.03% | — / `2.0G` (`61K`) | `PLATINUM` |
| `SB-Q6_K_XL` | 24.87 GiB | 0.0074 | 0.0016 | 0.0011 | 0.0214 | 0.0014 | 0.00657 | 98.64% | — / `5.3G` (`160K`) | `PLATINUM` |
| `SB-Q5_K_XL` | 20.82 GiB | 0.0082 | 0.0036 | 0.0031 | 0.0426 | 0.0054 | 0.01257 | 97.98% | `1.4G` (`41K`) / `9.4G` (`282K`) | `PLATINUM` |
| `SB-Q4_K_XL` (default) | 18.95 GiB | 0.0263 | 0.0205 | 0.0089 | 0.0543 | 0.0063 | 0.02326 | 96.98% | `3.3G` (`97K`) / `11.2G` (`338K`) | `PLATINUM` |
| `SB-IQ4_XS` | 17.73 GiB | 0.0325 | 0.0380 | 0.0131 | 0.0676 | 0.0158 | 0.03339 | 96.28% | `4.5G` (`134K`) / `12.5G` (`375K`) | `GOLD` |
| `SB-Q3_K_XL` | 16.11 GiB | 0.0614 | 0.0363 | 0.0316 | 0.0947 | 0.0251 | 0.04982 | 94.53% | `6.1G` (`183K`) / `14.1G` (`424K`) | `GOLD` |
| `SB-IQ3_XXS` | 14.84 GiB | 0.1082 | 0.0710 | 0.0601 | 0.1286 | 0.0374 | 0.08105 | 93.45% | `7.4G` (`221K`) / `15.4G` (`462K`) | `SILVER` |
| `SB-Q2_K_XL` | 13.39 GiB | 0.1411 | 0.1176 | 0.1051 | 0.2177 | 0.0621 | 0.12871 | 90.66% | `8.8G` (`265K`) / `16.8G` (`506K`) | `EXTREME` |
| `SB-IQ2_XXS` | 11.76 GiB | 0.2702 | 0.2494 | 0.2277 | 0.2959 | 0.1199 | 0.23263 | 86.36% | `10.4G` (`314K`) / `18.4G` (`555K`) | `EXTREME` |
| `SB-IQ1_M` | 11.18 GiB | 0.4120 | 0.3740 | 0.3590 | 0.4612 | 0.2017 | 0.36159 | 82.72% | `11.0G` (`331K`) / `19.0G` (`572K`) | `EXTREME` |

> **KV Cache Math (Q8_0 KV):** 16 full-attention GQA layers (48 linear/SSM layers use fixed recurrent state) (`34.00 KiB/tok` in `Q8_0` KV; `64.00 KiB/tok` BF16, `18.00 KiB/tok` Q4_0). Native single-request context cap is `256K`; larger token totals reflect total pooled KV capacity across concurrent streams.

### Companion ExLlamaV3 (`EXL3-SC`) Verified KLD Matrix

Measured with `exllamav3/eval/qbench.py` (`noise_floor: true`) against BF16 reference (`PPL 1.6867`, BF16 noise floor `0.000086 nats`):

| EXL3-SC Branch | Weight Footprint | Mean KLD (nats) | Median KLD | P90 KLD | PPL (BF16 → Quant) | Tier |
|---|---:|---:|---:|---:|---:|---|
| `4.00bpw_sc` | `12.27 GiB` | **0.00596** | `0.00167` | `0.01549` | `1.687 → 1.698` | `PLATINUM` |
| `3.50bpw_sc` | `10.86 GiB` | **0.01079** | `0.00306` | `0.02816` | `1.687 → 1.705` | `GOLD` |
| `3.00bpw_sc` | `9.44 GiB` | **0.02118** | `0.00608` | `0.05528` | `1.687 → 1.726` | `GOLD` |
| `2.50bpw_sc` | `8.02 GiB` | **0.04561** | `0.01326` | `0.11871` | `1.687 → 1.773` | `GOLD` |

## Hardware & Workload Fit

| Hardware | Workload Profile | Build | Size | Avail KV (GiB) | Max KV (BF16 / Q8_0 / Q4_0) | 128K Agents | Tier |
|---|---|---|---:|---:|---|---|---|
| 16 GB VRAM<br>(RTX 4080 / 5080 / 16GB Mac) | Interactive Chat (32K) | `SB-Q2_K_XL` | `13.39 GiB` | `0.6` | BF16: 17K tok<br>Q8_0: 33K tok<br>Q4_0: 63K tok | BF16: 0 (max 17K)<br>Q8_0: 0 (max 33K)<br>Q4_0: 0 (max 63K) | `EXTREME` |
| 16 GB VRAM<br>(RTX 4080 / 5080 / 16GB Mac) | Agentic Coding (128K+) | `SB-IQ2_XXS` | `11.76 GiB` | `2.2` | BF16: 43K tok<br>Q8_0: 82K tok<br>Q4_0: 155K tok | BF16: 0 (max 43K)<br>Q8_0: 0 (max 82K)<br>Q4_0: 1 agent | `EXTREME` |
| 24 GB VRAM<br>(RTX 3090 / 4090) | Interactive Chat (32K) | `SB-Q5_K_XL` | `20.82 GiB` | `1.2` | BF16: 22K tok<br>Q8_0: 41K tok<br>Q4_0: 78K tok | BF16: 0 (max 22K)<br>Q8_0: 0 (max 41K)<br>Q4_0: 0 (max 78K) | `PLATINUM` |
| 24 GB VRAM<br>(RTX 3090 / 4090) | Agentic Coding (128K+) | `SB-IQ4_XS` | `17.73 GiB` | `4.3` | BF16: 71K tok<br>Q8_0: 134K tok<br>Q4_0: 254K tok | BF16: 0 (max 71K)<br>Q8_0: 1 agent<br>Q4_0: 1 agent | `GOLD` |
| 32 GB VRAM<br>(RTX 5090 / 32GB Mac) | Interactive Chat (32K) | `SB-Q8_0` | `28.16 GiB` | `1.8` | BF16: 29K tok<br>Q8_0: 55K tok<br>Q4_0: 104K tok | BF16: 0 (max 29K)<br>Q8_0: 0 (max 55K)<br>Q4_0: 0 (max 104K) | `PLATINUM` |
| 32 GB VRAM<br>(RTX 5090 / 32GB Mac) | Agentic Coding (128K+) | `SB-Q6_K_XL` | `24.87 GiB` | `5.1` | BF16: 82K tok<br>Q8_0: 154K tok<br>Q4_0: 291K tok | BF16: 0 (max 82K)<br>Q8_0: 1 agent<br>Q4_0: 2 agents | `PLATINUM` |
| 32 GB VRAM<br>(RTX 5090 / 32GB Mac) | Multi-Agent Swarm / Parallel Coding | `SB-Q4_K_XL` | `18.95 GiB` | `11.1` | BF16: 176K tok<br>Q8_0: 332K tok<br>Q4_0: 628K tok | BF16: 1 agent<br>Q8_0: 2 agents<br>Q4_0: 4 agents | `PLATINUM` |
| 48 GB VRAM<br>(RTX 6000 Ada / Dual 3090) | Agentic Coding (128K+) | `SB-Q8_0` | `28.16 GiB` | `17.4` | BF16: 282K tok<br>Q8_0: 531K tok<br>Q4_0: 1.03M tok | BF16: 2 agents<br>Q8_0: 4 agents<br>Q4_0: 7 agents | `PLATINUM` |
| 48 GB VRAM<br>(RTX 6000 Ada / Dual 3090) | Long-Context Research (256K–1M) & Swarm | `SB-Q4_K_XL` | `18.95 GiB` | `26.7` | BF16: 429K tok<br>Q8_0: 808K tok<br>Q4_0: 1.56M tok | BF16: 3 agents<br>Q8_0: 6 agents<br>Q4_0: 11 agents | `PLATINUM` |
| 64 GB Unified<br>(Dual 5090 / 64GB Mac) | Studio Ceiling & Agentic Coding (128K+) | `SB-Q8_0` | `28.16 GiB` | `33.4` | BF16: 535K tok<br>Q8_0: 1.03M tok<br>Q4_0: 1.95M tok | BF16: 4 agents<br>Q8_0: 7 agents<br>Q4_0: 14 agents | `PLATINUM` |
| 64 GB Unified<br>(Dual 5090 / 64GB Mac) | Multi-Agent Swarm / Long-Context (256K–1M) | `SB-Q4_K_XL` | `18.95 GiB` | `42.6` | BF16: 682K tok<br>Q8_0: 1.32M tok<br>Q4_0: 2.48M tok | BF16: 5 agents<br>Q8_0: 10 agents<br>Q4_0: 18 agents | `PLATINUM` |
| 128 GB Unified<br>(GB10 / Mac Studio / Quad-GPU) | Reference Ceiling & Long-Context (256K–1M+) | `SB-Q8_0` | `28.16 GiB` | `97.3` | BF16: 1.59M tok<br>Q8_0: 3.00M tok<br>Q4_0: 5.67M tok | BF16: 12 agents<br>Q8_0: 22 agents<br>Q4_0: 43 agents | `PLATINUM` |
| 128 GB Unified<br>(GB10 / Mac Studio / Quad-GPU) | High-Concurrency Multi-Agent Swarm | `SB-Q4_K_XL` | `18.95 GiB` | `106.5` | BF16: 1.75M tok<br>Q8_0: 3.29M tok<br>Q4_0: 6.21M tok | BF16: 13 agents<br>Q8_0: 25 agents<br>Q4_0: 47 agents | `PLATINUM` |

> **KV Cache Budget Assumptions.** 16 full-attention GQA layers (48 GDN linear-attention layers use fixed recurrent state) × `4` KV heads × `256` head dim → `BF16` = `64.0 KiB/tok` (`8.00 GiB / 128K`), `Q8_0` = `34.0 KiB/tok` (`4.25 GiB / 128K`), `Q4_0` = `18.0 KiB/tok` (`2.25 GiB / 128K`). Budgets reserve `1.5–2.5 GiB` for CUDA/Metal/Vulkan compute graphs and activation scratch.

## Interactive Command Builder & Workload Presets

Customize hardware, KV cache quantization, context window (`32K–1M`), concurrency, vision (`mmproj`), MTP speculative decoding, and Engram storage (`SSD / RAM / GPU`) interactively: **[Open SuperBolt Command Builder ↗](https://superboltlabs.com/configure.html?model=Qwen3.8-27B&format=gguf)**

<details>
<summary><strong>Preset 1 — Chat (32K · Q8_0 / FP8 KV · Fast C=1)</strong></summary>

```bash
# Speculative MTP / DFlash2 enabled for low-latency single-user decode
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 32768 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --mmproj ./models/Qwen3.8-27B/Qwen3.8-27B-mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080
```

</details>

<details>
<summary><strong>Preset 2 — Agentic Coding (128K · Tool Use · Multi-Turn)</strong></summary>

```bash
# Speculative MTP / DFlash2 enabled for low-latency single-user decode
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 131072 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --parallel 2 --jinja --mmproj ./models/Qwen3.8-27B/Qwen3.8-27B-mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080
```

</details>

<details>
<summary><strong>Preset 3 — Ultra-Long Context (256K–1M · Q4_0 / NVFP4-4o6K KV)</strong></summary>

```bash
# Speculative MTP / DFlash2 enabled for low-latency single-user decode
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 262144 --flash-attn on -ctk q4_0 -ctv q4_0 -ngl 99 --jinja --mmproj ./models/Qwen3.8-27B/Qwen3.8-27B-mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080
```

</details>

<details>
<summary><strong>Preset 4 — High-Concurrency Multi-Agent (C=8–16 · Continuous Batching)</strong></summary>

```bash
# Speculative MTP / DFlash2 enabled for low-latency single-user decode
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 65536 --parallel 8 --cont-batching --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --mmproj ./models/Qwen3.8-27B/Qwen3.8-27B-mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080
```

</details>

## Quickstart — Don't Have an Engine Yet?

- **1-Click Desktop App (LM Studio):** [Open `superbolt-labs/Qwen3.8-27B-GGUF` in LM Studio ↗](https://model.lmstudio.ai/download/superbolt-labs/Qwen3.8-27B-GGUF) (macOS Metal, Windows, Linux — zero CLI setup).
- **Hugging Face Hub Native Launcher:** YAML frontmatter (`library_name: gguf`, `base_model`, `quantized_by`) unlocks the **Use this model** button at the top of this repo.

### 1-Command Docker (NVIDIA GPU)

```bash
docker run --rm --gpus all -p 8080:8080 ghcr.io/ggml-org/llama.cpp:server-cuda -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL --ctx-size 32768 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --host 0.0.0.0 --port 8080
```

### 1-Line OS Install + Run

```bash
# macOS (Apple Silicon Metal — Homebrew + llama.cpp)
brew install llama.cpp && llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL --ctx-size 32768 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja

# Linux (Ollama one-line install + direct HF pull)
curl -fsSL https://ollama.com/install.sh | sh && ollama run hf.co/superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL

# Windows PowerShell (winget + Ollama)
winget install Ollama.Ollama && ollama run hf.co/superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL
```

## Already Have an Engine? (Runbooks by Hardware & Workload)

### NVIDIA Blackwell (RTX 5090 · 5080 · 5070 Ti · 5070 · 5060 Ti · 5060 · DGX Spark GB10)

#### Featured: Basalt (`github.com/jesdga95/basalt` — Native Blackwell `sm_120` / `sm_121`)

```bash
# Built specifically for NVIDIA Blackwell (RTX 50-series & DGX Spark GB10):
# native sm_120/sm_121 kernels, --kv fp8|int8, and hybrid VRAM/RAM expert offloading.
hf download superbolt-labs/Qwen3.8-27B-GGUF Qwen3.8-27B-SB-Q4_K_XL.gguf --local-dir ./models/Qwen3.8-27B

# Convert GGUF (or EXL3) cleanly into a .basalt container
python3 tools/convert/convert.py --gguf ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --out ./models/Qwen3.8-27B.basalt

# Serve OpenAI-compatible API (or pass --config basalt_config.json)
bin/basalt serve --model ./models/Qwen3.8-27B.basalt \
  --max-context 32768 \
  --kv fp8 \
  --parallel 4 \
  --host 127.0.0.1 --port 8080
```

#### `llama.cpp` (`llama-server -hf` · CUDA)

```bash
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 32768 \
  --flash-attn on \
  -ctk q8_0 -ctv q8_0 \
  -ngl 99 \
  --jinja \
  --host 127.0.0.1 --port 8080
```

### NVIDIA Ada & Ampere (RTX 4090 · 4080 · 4070 · 4060 · RTX 3090 · 3080 · 3060)

#### `llama.cpp` (`llama-server -hf`)

```bash
# Full GPU offload on 24 GiB+ cards (RTX 4090 / 3090).
# On 12–16 GiB cards (RTX 3060 / 4060 Ti / 4070), add `-ot exps=CPU` for MoE expert offload to RAM.
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL \
  --ctx-size 32768 \
  --flash-attn on \
  -ctk q8_0 -ctv q8_0 \
  -ngl 99 \
  --jinja \
  --host 127.0.0.1 --port 8080
```

#### `ik_llama.cpp` (Fused MoE + Hybrid RAM/VRAM Offload)

```bash
# High-speed GGUF fork (github.com/ikawrakow/ik_llama.cpp) — huge throughput win on 3090/4090/3060
# -fmoe enables fused MoE kernels (omit on dense models); -ot exps=CPU keeps attention + KV in VRAM
hf download superbolt-labs/Qwen3.8-27B-GGUF Qwen3.8-27B-SB-Q4_K_XL.gguf --local-dir ./models/Qwen3.8-27B

./build/bin/llama-server -m ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf \
  -c 32768 -fa -fmoe -ctk q8_0 -ctv q8_0 -ngl 99 -ot exps=CPU \
  --host 127.0.0.1 --port 8080
```

#### Ollama · LM Studio (`lms`) · KoboldCpp · Strata

```bash
# Ollama (CUDA)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama run hf.co/superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL

# LM Studio CLI (`lms`)
lms get superbolt-labs/Qwen3.8-27B-GGUF@SB-Q4_K_XL --gguf && lms load Qwen3.8-27B-SB-Q4_K_XL --gpu max --context-length 32768 --yes && lms server start --port 1234

# KoboldCpp (CUDA)
koboldcpp --model ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --usecuda --gpulayers -1 --flashattention --quantkv 1 --contextsize 32768 --port 5001

# Strata (OpenAI + Anthropic local gateway)
strata launch --model sb-q4_k_xl --context 32768 --port 8080 --no-tui --yes
```

### High-Concurrency & Multi-Agent Serving (C=4 to C=64)

```bash
# vLLM (GGUF via `uv pip install vllm-gguf-plugin`; pass upstream --tokenizer for exact chat template)
vllm serve ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --tokenizer Qwen/Qwen3.8-27B --max-model-len 32768 --gpu-memory-utilization 0.90 --host 127.0.0.1 --port 8000

# SGLang (RadixAttention prefix caching for multi-agent shared system prompts)
python3 -m sglang.launch_server --model-path ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --tokenizer-path Qwen/Qwen3.8-27B --load-format gguf --context-length 32768 --mem-fraction-static 0.88 --host 127.0.0.1 --port 30000

# llama-server (multi-slot continuous batching)
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL --parallel 8 --cont-batching --ctx-size 65536 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --host 127.0.0.1 --port 8080

# Basalt on Blackwell (--parallel N) & Strata managed multi-client gateway
bin/basalt serve --model ./models/Qwen3.8-27B.basalt --max-context 32768 --kv fp8 --parallel 8 --host 127.0.0.1 --port 8080
strata serve --profile ./strata-model.json --host 127.0.0.1 --port 8080
```

> **Note on Hyperflare:** Hyperflare supports SuperBolt `MXFP8` / `NVFP4` / Flare Core checkpoints (not GGUF or EXL3). For Blackwell Flare deployment, use our companion `*-MXFP8` or `*-FLARE` repositories.

### Apple Silicon (M1 · M2 · M3 · M4 — Unified Metal Memory)

```bash
# llama.cpp (Metal acceleration is enabled by default; reserve ~20% unified RAM for macOS)
brew install llama.cpp && llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL --ctx-size 32768 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --host 127.0.0.1 --port 8080

# Ollama (Metal + Flash Attention + Q8_0 KV)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama run hf.co/superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL

# LM Studio CLI (`lms`) & KoboldCpp (native Metal — omit --usecuda)
lms get superbolt-labs/Qwen3.8-27B-GGUF@SB-Q4_K_XL --gguf && lms load Qwen3.8-27B-SB-Q4_K_XL --gpu max --context-length 32768 --yes
koboldcpp --model ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --gpulayers -1 --flashattention --quantkv 1 --contextsize 32768 --port 5001
```

### AMD Radeon & Strix Halo (Radeon AI PRO R9700 · RX 9070 XT · RX 7900 XTX / XT · Ryzen AI Max+ 395)

```bash
# llama.cpp — Vulkan (plug-and-play across RDNA 3/3.5/4 incl. R9700, 9070 XT, 7900 XTX, Strix Halo unified RAM)
# For ROCm builds (-DGGML_HIP=ON), the same llama-server command runs natively on HIP.
llama-server -hf superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL --ctx-size 32768 --flash-attn on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja --host 127.0.0.1 --port 8080

# Ollama (ROCm)
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama run hf.co/superbolt-labs/Qwen3.8-27B-GGUF:SB-Q4_K_XL

# LM Studio (Vulkan / ROCm) & KoboldCpp (Vulkan)
lms get superbolt-labs/Qwen3.8-27B-GGUF@SB-Q4_K_XL --gguf && lms load Qwen3.8-27B-SB-Q4_K_XL --gpu max --context-length 32768 --yes
koboldcpp --model ./models/Qwen3.8-27B/Qwen3.8-27B-SB-Q4_K_XL.gguf --usevulkan --gpulayers -1 --flashattention --quantkv 1 --contextsize 32768 --port 5001
```

## Acknowledgments & Citations

- **Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (upstream license: `apache-2.0`).
- **Quantization, Model X-Ray & Receipts:** [Superbolt Labs](https://huggingface.co/superbolt-labs) — repository telemetry includes `model_xray.json`, `gguf_5domain_kld.json`, and `model.imatrix.gguf`.
- **GGUF Ecosystem:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-quantize`, `llama-imatrix`, `llama-server`, and the GGUF container specification).
- **Evaluation Benchmarks:** NVIDIA Nemotron multi-domain corpus (disjoint KLD calibration/scoring).
