---
license: apache-2.0
base_model:
- Qwen/Qwen4-35B-A3B
- Qwen/Qwen3.8-Flash-Next
tags:
- qwen4
- dual-ple
- moe
- llama.cpp
- basalt
---

# Qwen4-35B-A3B + Dual-PLE Graft

**Multimodal MoE backbone with grafted Qwen 3.8 Flash Next n-gram alignment (`SwiGLU-4096` + `W_v` Cosine Gate)**

[![Technical Report](https://img.shields.io/badge/GitHub-Technical%20Report-181717?logo=github)](https://github.com/marekoth/qwen4-dual-ple)
[![llama.cpp Fork](https://img.shields.io/badge/llama.cpp-Dual--PLE%20v1.0-blue?logo=github)](https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/tag/dual-ple-v1.0)
[![Basalt Fork](https://img.shields.io/badge/Basalt-Dual--PLE%20v1.0-orange?logo=github)](https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/tag/dual-ple-v1.0)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](https://opensource.org/licenses/Apache-2.0)

![Qwen4-35B-A3B + Dual-PLE Graft Architecture](https://cdn-uploads.huggingface.co/production/uploads/69260bc9a81b0a6528763f98/XOnURhjIdFvMpyeuTeusa.jpeg)
---

## Overview

This repository provides the trained **SwiGLU-4096 Dual-PLE Aligner** (`dual_ple_swiglu_15m_v3_s100.safetensors` and `dual_ple_swiglu_15m_v3_s100.bin`) for grafting **Qwen 3.8 Flash Next** Per-Layer Token Embeddings (PLE) onto a stock **Qwen4-35B-A3B** backbone at **Layer 2 (`blk.1`)**.

* **Parallel 16-Head N-Gram Lookups:** Queries stock Qwen4 PLE (`IQ4_NL`) and SVD-projected Qwen 3.8 Flash Next PLE (`Q8_0`, `160-d → 128-d`) in parallel from `[t_i, t_{i-1}, t_{i-2}]`.
* **Residual SwiGLU-4096 Alignment:** Projects the secondary `e_38` (2048-d) embeddings into Qwen4's native `W_v` space (`val_38`).
* **GPU Cosine Gating (`cos > 0.35`):** Dynamically filters misaligned or hash-colliding n-gram signals in `W_v` space before multiplying by the native Key Gate (`Conv1D → SiLU`).
* **Zero Upfront RAM/VRAM Overhead:** The 40.53 GiB `Q8_0` secondary PLE table is read lazily via `mmap` (`MADV_RANDOM`), allowing full execution alongside a 16 GB VRAM setup.

---

## 1. Setup

### Required Files

| Component | File | Notes |
| :--- | :--- | :--- |
| **Dual-PLE Aligner** | `dual_ple_swiglu_15m_v3_s100.safetensors` (or `.bin`) | Download directly from this repository |
| **Secondary PLE Table** | `qwen4-ple-graft-00002-of-00002.gguf` (40.53 GiB) | Projected Qwen 3.8 `Q8_0` PLE table (`mmap`-loaded) |
| **Base Model** | `Qwen4-35B-A3B` | Any GGUF quant for `llama.cpp`, or a single-file `.basalt` pack for `Basalt` |

### Option A: `llama.cpp` (Linux x64, CUDA 13 — RTX 30/40/50)

```bash
mkdir -p llama-dual-ple && cd llama-dual-ple
wget [https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/download/dual-ple-v1.0/llama-cpp-dual-ple-linux-x64-cuda13.tar.gz](https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/download/dual-ple-v1.0/llama-cpp-dual-ple-linux-x64-cuda13.tar.gz)
tar -xzf llama-cpp-dual-ple-linux-x64-cuda13.tar.gz
```

### Option B: `Basalt` (Linux x64, `sm_120` / RTX 50 series)

```bash
mkdir -p basalt-dual-ple && cd basalt-dual-ple
wget [https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/download/dual-ple-v1.0/basalt-dual-ple-linux-x64-sm120.tar.gz](https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/download/dual-ple-v1.0/basalt-dual-ple-linux-x64-sm120.tar.gz)
tar -xzf basalt-dual-ple-linux-x64-sm120.tar.gz

# Attach Dual-PLE table & aligner into a single .basalt file
python tools/convert/dual_ple_attach.py \
  --model /path/to/Qwen4-35B-A3B.basalt \
  --graft-gguf /path/to/qwen4-ple-graft-00002-of-00002.gguf \
  --aligner /path/to/dual_ple_swiglu_15m_v3_s100.safetensors \
  --alpha-v 0.75 --cos-min 0.35
```

---

## 2. How to Use

### Running with `llama.cpp`

Export the environment variables once in your shell:

```bash
export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
export DUAL_PLE_GGUF=/path/to/qwen4-ple-graft-00002-of-00002.gguf
export DUAL_PLE_MLP=/path/to/dual_ple_swiglu_15m_v3_s100.safetensors
export DUAL_PLE_ALPHA_V=0.75
export DUAL_PLE_WV_COS_GATE=1
export DUAL_PLE_COS_MIN=0.35
```

**OpenAI-Compatible Server (`llama-server`, 16 GB VRAM configuration):**

```bash
./llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  --host 0.0.0.0 --port 8080 -c 32768 \
  -ngl 99 -ctk q8_0 -ctv q8_0 -fa on --lazy-mode on \
  -ot 'per_layer_token_embd=CPU,blk\.[2-3][0-9]\.ffn_.*_exps\.=CPU'
```

Open `http://localhost:8080` in your browser or send API requests to `http://localhost:8080/v1/chat/completions`.

**Interactive CLI (`llama-cli`):**

```bash
./llama-cli \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -c 32768 --temp 0.7 --top-p 0.95 --top-k 20 \
  -ngl 99 -ctk q8_0 -ctv q8_0 -fa on --lazy-mode on \
  -ot 'per_layer_token_embd=CPU,blk\.[2-3][0-9]\.ffn_.*_exps\.=CPU'
```

### Running with `Basalt`

```bash
./bin/basalt --model /path/to/Qwen4-35B-A3B.basalt
```

Basalt automatically reads `alpha_v=0.75`, `cos_min=0.35`, and `wv_cos_gate=true` directly from the `.basalt` pack metadata.

---

## 3. Runtime Controls & Tuning

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `DUAL_PLE_ALPHA_V` | `0.75` (`0.0` in `llama.cpp` if unset) | Blend strength of the aligned Qwen 3.8 Value signal (`0.0` = stock Qwen4) |
| `DUAL_PLE_WV_COS_GATE` | `1` (`Basalt`) / `0` (`llama.cpp`) | Enables `W_v`-space cosine gate to suppress hash-collision noise |
| `DUAL_PLE_COS_MIN` | `0.35` | Minimum cosine similarity threshold for the gate |
| `DUAL_PLE_DISABLE` | `0` | (`Basalt` only) Set to `1` to bypass Dual-PLE and run stock PLE for A/B testing |

> **Memory Note:** The 40.53 GiB `Q8_0` secondary PLE table is read lazily via `mmap` (`MADV_RANDOM`), so it does not load into VRAM or system RAM upfront.

---

## Links & Resources

* **Main Repo & Technical Report:** [marekoth/qwen4-dual-ple](https://github.com/marekoth/qwen4-dual-ple)
* **llama.cpp Fork & Releases:** [marekoth/Qwen4-Dual-PLE-llama.cpp](https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/tag/dual-ple-v1.0)
* **Basalt Fork & Releases:** [marekoth/Qwen4-Dual-PLE-Basalt](https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/tag/dual-ple-v1.0)