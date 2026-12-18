---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - Qwen/Qwen3.8-Flash-Next
tags:
  - qwen4
  - dual-ple
  - llama.cpp
  - basalt
---

# Qwen4-35B-A3B-Dual-PLE

- **Main Repo / Technical Report:** [marekoth/qwen4-dual-ple](https://github.com/marekoth/qwen4-dual-ple)
- **llama.cpp Fork & Releases:** [marekoth/Qwen4-Dual-PLE-llama.cpp](https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/tag/dual-ple-v1.0)
- **Basalt Fork & Releases:** [marekoth/Qwen4-Dual-PLE-Basalt](https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/tag/dual-ple-v1.0)

This repository provides the trained **SwiGLU-4096 Dual-PLE Aligner** (`dual_ple_swiglu_15m_v3_s100.safetensors` and `dual_ple_swiglu_15m_v3_s100.bin`).

---

## 1. Setup

### Required Files
1. Download `dual_ple_swiglu_15m_v3_s100.safetensors` (or `.bin`) from this repository.
2. Have the projected Qwen 3.8 `Q8_0` secondary PLE table (`qwen4-ple-graft-00002-of-00002.gguf`, 40.53 GiB).
3. Have a stock `Qwen4-35B-A3B` model (any GGUF quant for `llama.cpp`, or a single-file `.basalt` pack for `Basalt`).

### Option A: `llama.cpp` (Linux x64, CUDA 13 — RTX 30/40/50)
```bash
mkdir -p llama-dual-ple && cd llama-dual-ple
wget https://github.com/marekoth/Qwen4-Dual-PLE-llama.cpp/releases/download/dual-ple-v1.0/llama-cpp-dual-ple-linux-x64-cuda13.tar.gz
tar -xzf llama-cpp-dual-ple-linux-x64-cuda13.tar.gz
```

### Option B: `Basalt` (Linux x64, `sm_120` / RTX 50 series)
```bash
mkdir -p basalt-dual-ple && cd basalt-dual-ple
wget https://github.com/marekoth/Qwen4-Dual-PLE-Basalt/releases/download/dual-ple-v1.0/basalt-dual-ple-linux-x64-sm120.tar.gz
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

Set the environment variables once:
```bash
export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
export DUAL_PLE_GGUF=/path/to/qwen4-ple-graft-00002-of-00002.gguf
export DUAL_PLE_MLP=/path/to/dual_ple_swiglu_15m_v3_s100.safetensors
export DUAL_PLE_ALPHA_V=0.75
export DUAL_PLE_WV_COS_GATE=1
export DUAL_PLE_COS_MIN=0.35
```

**OpenAI-compatible Server (`llama-server`, 16 GB VRAM flags):**
```bash
./llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  --host 0.0.0.0 --port 8080 -c 32768 \
  -ngl 99 -ctk q8_0 -ctv q8_0 -fa on --lazy-mode on \
  -ot 'per_layer_token_embd=CPU,blk\.[2-3][0-9]\.ffn_.*_exps\.=CPU'
```
Then open `http://localhost:8080` in your browser or send requests to `http://localhost:8080/v1/chat/completions`.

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
Basalt reads `alpha_v=0.75`, `cos_min=0.35`, and `wv_cos_gate=true` directly from the pack metadata.

---

## 3. Runtime Controls & Tuning

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `DUAL_PLE_ALPHA_V` | `0.75` (`0.0` in llama.cpp if unset) | Blend strength of the aligned Qwen 3.8 Value signal (`0.0` = stock Qwen4) |
| `DUAL_PLE_WV_COS_GATE` | `1` (Basalt) / `0` (llama.cpp) | Enables `W_v` space cosine gate to suppress hash-collision noise |
| `DUAL_PLE_COS_MIN` | `0.35` | Minimum cosine similarity threshold for the gate |
| `DUAL_PLE_DISABLE` | `0` | (`Basalt` only) Set to `1` to bypass Dual-PLE and run stock PLE for A/B testing |

> **Memory Note:** The 40.53 GiB `Q8_0` secondary PLE table is read lazily via `mmap` (`MADV_RANDOM`), so it does not load into VRAM or system RAM upfront.
