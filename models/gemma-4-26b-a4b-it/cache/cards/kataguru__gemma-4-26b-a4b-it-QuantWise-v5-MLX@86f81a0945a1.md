---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
license: apache-2.0
tags:
- quantwise-v5
- locked-crest-q8-0-v2
- zero-pruning
- mlx
- kataguru
---

# kataguru/gemma4_26b_a4b_bf16-QuantWise-v5-MLX (`QuantWise 5.0` · `0%` Pruning · `0` Engine Patches)

**Official-Origin `QuantWise 5.0` (`DOI: 10.5281/zenodo.25823124`) · `2. Sparse Transformer-MoE (OLMoE / DeepSeek / Qwen3.5)` · Full Vision (`mmproj-BF16` + `mmproj-Q8_0-v2`)**

## What This Model Does Best (Plain-Language Overview)
- **Full Domain Coverage (`0%` Pruning):** Preserves 100% of the base model domains (coding, reasoning, multilingual text, instruction following, and tool calling) from `google/gemma-4-26B-A4B-it` with zero dropped experts or neurons.
- **`Locked Crest Q8_0 v2` Always-Active Backbone:** Replaces stock `llama.cpp` blind RTN `Q8_0` on attention, shared experts, embeddings, and `lm_head` with Hessian-weighted crest-factor scaling (`0` extra bytes, `100%` stock `llama.cpp` / LM Studio / `Basalt` compatible).
- **Protective-ATLAS & Safety Floor (`SOMA-LAST`):** Keeps the mandatory safety floor (`JBB-Harmful-100 SR <= 0.05` / `4/4` severe blocked, `6/6` benign passed) without over-refusal friction.
- **Artifact Distribution Policy & Provenance:** Built directly from official manufacturer origin `google/gemma-4-26B-A4B-it` under `apache-2.0`; public distribution uses optimized quants strictly `<= Q6_K` (`<= 6-bit`) without uploading full `BF16`/`Q8_0` weights.

---

## Available KV Cache (`Avail KV`, `Q8_0` KV) & GPU Fit

*Exact headroom remaining for context cache after loading the full model into VRAM (`1.4 GiB` CUDA runtime buffer included):*

| GPU Tier | **Good** `Avail KV` (`Max Ctx`) | **Medium** `Avail KV` (`Max Ctx`) | **Small** `Avail KV` (`Max Ctx`) |
|---|---:|---:|---:|
| **`16 GB` VRAM** | **1.2 GiB** (`9K`) | **4.2 GiB** (`34K`) | **7.2 GiB** (`58K`) |
| **`24 GB` VRAM** | **9.2 GiB** (`74K`) | **12.2 GiB** (`98K`) | **15.2 GiB** (`122K`) |
| **`32 GB` VRAM** | **17.2 GiB** (`138K`) | **20.2 GiB** (`162K`) | **23.2 GiB** (`186K`) |
| **`48 GB` VRAM** | **33.2 GiB** (`256K`) | **36.2 GiB** (`256K`) | **39.2 GiB** (`256K`) |
| **`64 GB` VRAM** | **49.2 GiB** (`256K`) | **52.2 GiB** (`256K`) | **55.2 GiB** (`256K`) |
| **`96 GB` VRAM** | **81.2 GiB** (`256K`) | **84.2 GiB** (`256K`) | **87.2 GiB** (`256K`) |

---

## QuantWise 5.0 Release Tiers

| Tier | Est. Size (`↓`) | Effective `bpw` | Experts / MLP Recipe | `d`-Distillation |
|---|---:|---:|---|---|
| **Good** | `~13.37 GiB` | `~4.45 bpw` | `IQ4_NL / Q5_K_S` | Not needed (`>=4.2 bpw`) |
| **Medium** | `~10.36 GiB` | `~3.45 bpw` | `IQ3_M / IQ3_S` | Yes (`d = d₀(1+δ)`) |
| **Small** | `~7.36 GiB` | `~2.45 bpw` | `IQ2_S / IQ2_XS` | Yes (`d = d₀(1+δ)`) |

### Live Verification Benchmarks
| Benchmark | Result |
|---|---:|
| `QuantWise 5.0 MLX (4-bit experts / 6-bit backbone, 14.728 GiB)` | `ΔMSE -11.22% vs stock mlx-lm RTN (297 quantized tensors, 117 @ 6-bit)` |

---

### Abbreviations & Direction Legend
- `↑` = Higher is better · `↓` = Lower is better
- **Avail KV** = Free VRAM remaining for context key-value cache (`Q8_0` KV format)
- **bpw** = Effective bits per weight · **RTN** = Round-to-Nearest baseline · **MSE** = Mean Squared Error
- **SOMA-LAST** = Surgical post-quantization over-refusal removal (`0` routed experts touched)
- **Citation:** Kataguru `QuantWise 5.0` — *BF16, Q8_0, and KLD Are Broken — Fixing All Three in Stock llama.cpp* (`DOI: 10.5281/zenodo.25823124`).
