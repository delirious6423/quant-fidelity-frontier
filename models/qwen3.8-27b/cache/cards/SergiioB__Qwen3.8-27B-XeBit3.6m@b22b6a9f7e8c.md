---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - quantization
  - xebit
  - xebit3
  - xebit-mixed
  - gptq
  - intel-xpu
  - xe-serve
  - vllm
  - qwen3.8
  - battlemage
---

# Qwen3.8-27B-XeBit3.6m

> **Note on the Hugging Face "Model size" badge:** Hugging Face counts raw safetensors element shapes. Because `XeBit3`/`XeBit4` packs multiple low-bit weights into each `int32` (`q_pack`), the Hub badge displays a fraction of the logical parameter count. This checkpoint contains the full **27B `Qwen3.8-27B`** weights.

**`XeBit3.6m`** (`xebit_mixed/1`, `layout: xebit_mixed_v1`, `3.595 bpw` effective decoder precision) quantization of `Qwen3.8-27B` for Intel Arc Xe2 GPUs — supported natively by **[`SergiioB/xe-serve` (`v0.2.0+`)](https://github.com/SergiioB/xe-serve)** and **[`SergiioB/vllm-hf-int4-g16-xpu` (`v0.8.0+`)](https://github.com/SergiioB/vllm-hf-int4-g16-xpu)**.

## Architecture & Bit Allocation

- **136 high-sensitivity modules in `XeBit4` (`4.255 bpw`):** boundary layers (`L00, L01, L62, L63`), `mlp.down_proj`, and `linear_attn.out_proj`.
- **360 decoder modules in `XeBit3` (`3.255 bpw`):** all remaining large linear projections (`496/496` quantized modules; every fused projection group is 100% bit-homogeneous).
- **Rotation & Packing:** `HadAutoNoPerm` (`had_seed=101`, `had_block=128` when `K % 128 == 0` else `64`), group size `16`, fail-closed `sign_sha256_by_k` verification.
- **Untied BF16 residuals:** `embed_tokens` + `lm_head` (`4.74 GiB`), vision tower, norms, and MTP weights remain BF16.
- **Byte integrity:** `tensor_sha256_manifest.json` (SHA-256 `0f4a666e8cd3969cfd22445728680627f1d21f9e7144fd1a9b56abd3a55b72ec`) hashes all `2,191` tensors (`496/496` packed pairs verified bit-exact roundtrip).

## 64-Layer Quality & Speed (`1× Intel Arc Pro B70`, 230 W)

True-causal 64-layer KL divergence against BF16 (see `xebit3_mixed_pareto_64l.json`) — **`XeBit3.6m` beats standard 4-bit `GPTQ-G128` (`0.0494` WT2 / `0.3020` Code) at 3.60 bpw**:

| Format | Bits / Weight | Decoder Size | Total GPU Alloc (`xe-serve` @ 4K / 32K) | WT2 KL ↓ | WT2 Top-1 ↑ | Code KL ↓ | `xe-serve v0.2.0` (`1× B70`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `XeBit4` (`GPTQ-G16`) | `4.26 bpw` | `12.06 GiB` | `17.3` / `19.05 GiB` | `0.0164` | `95.01%` | `0.0897` | `30.5` serial · `145.2` Code / `109.6` Math (`+ DFlash-2`) |
| **`XeBit3.6m` (this repo)** | **`3.60 bpw`** | **`10.19 GiB`** | **`15.41` / `17.16 GiB`** | **`0.0436`** | **`91.54%`** | **`0.2370`** | **`31.1` serial · `152.2` Code / `107.1` Math (`+ DFlash-2`)** |
| `XeBit3` | `3.26 bpw` | `9.23 GiB` | `14.45` / `16.20 GiB` | `0.0652` | `89.43%` | `0.3245` | `30.5` serial · `145.6` Code / `109.2` Math (`+ DFlash-2`) |

> **VRAM note:** Because `Qwen3.8-27B` keeps `4.74 GiB` of untied BF16 `embed_tokens` + `lm_head` and `xe-serve` reserves `1.00 GiB` for driver residency, `XeBit3.6m` is recommended for **24–32 GB Intel Arc GPUs (`Arc Pro B60 / B65 / B70`)**. Live hardware verification was performed on 1× Intel Arc Pro B70 (32 GB, `bmg_g31`).

## Quick Start

### Option 1: `xe-serve` (`v0.2.0+`, Native C++20 — Fastest, Single Binary, + `DFlash-2`)

**Requirements:** Linux with Intel GPU compute runtime (`intel-level-zero-gpu` / `libze-dev`), `cmake >= 3.20`, `g++` (C++20), and the Hugging Face CLI (`pip install -U huggingface_hub` if `hf` is not installed). `./install.sh` automatically compiles or downloads the SHA-256-verified 0-spill Xe2 kernel pack (`bmg_g21`, `bmg_g31`, and `.spv`) and builds `./build/xe-serve`.

```bash
# 1. Clone and install xe-serve
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh

# 2. Download Qwen3.8-27B-XeBit3.6m + optional DFlash-2 speculative drafter
hf download SergiioB/Qwen3.8-27B-XeBit3.6m --local-dir ./models/qwen38-xebit3.6m
hf download SergiioB/Qwen3.8-27B-DFlash2-XeBit4 --local-dir ./models/qwen38-dflash2

# 3a. Serve with DFlash-2 + C-INT4 32K draft lm_head (152.2 tok/s Code --no-think, 107.1 tok/s Math on 1× B70)
./build/xe-serve serve \
  --model ./models/qwen38-xebit3.6m \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --max-seq 32768 \
  --port 8000

# 3b. Or serve standalone without a drafter (31.1 tok/s serial on 1× B70)
# ./build/xe-serve serve --model ./models/qwen38-xebit3.6m --max-seq 32768 --port 8000
```

Test the running OpenAI-compatible API with `curl` (or run a single-turn CLI chat):

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","stream":true,"max_tokens":256,"messages":[{"role":"user","content":"Write a Python binary search function."}]}'
```

> **Context length (`--max-seq`):** Defaults to `32768` tokens; adjust `--max-seq` (e.g., `8192`, `16384`, `32768`, `65536`, `131072`) to fit your GPU VRAM — `xe-serve` checks the memory budget before allocating.
>
> **Linux GPU permissions:** If `./install.sh` warns about `/dev/dri/renderD128`, run `sudo usermod -aG render,video $USER && newgrp render`.

### Option 2: `vLLM XPU` + `vllm-hf-int4-g16-xpu` (`v0.8.0+`, Native Level-Zero Plugin)

Run inside `vllm/vllm-openai-xpu:v0.31.0`:

```bash
# 1. Clone and install the XeBit / HF-INT4-G16 vLLM plugin (v0.8.0+)
git clone https://github.com/SergiioB/vllm-hf-int4-g16-xpu.git && cd vllm-hf-int4-g16-xpu
pip install --no-deps --no-build-isolation -e .

# (Optional — Arc Pro B50 / B60 bmg_g21 only: rebuild the 0-spill AOT zebin pack for bmg_g21)
# HF_INT4_G16_OCLOC_DEVICE=bmg_g21 bash hf_int4_g16_xpu/native/build_kernels.sh

# 2. Download the checkpoint
hf download SergiioB/Qwen3.8-27B-XeBit3.6m --local-dir ./models/qwen38-xebit3.6m

# 3. Serve with native Level-Zero XeBit3 + XeBit4 kernels
HF_INT4_G16_BACKEND=native \
vllm serve ./models/qwen38-xebit3.6m \
  --quantization xebit \
  --served-model-name default \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --max-num-seqs 96 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
```

To verify every tensor SHA-256 and bit-exact pack/unpack roundtrip against `tensor_sha256_manifest.json`:

```bash
python3 -m hf_int4_g16_xpu.tensor_manifest ./models/qwen38-xebit3.6m --pack-unpack
```
