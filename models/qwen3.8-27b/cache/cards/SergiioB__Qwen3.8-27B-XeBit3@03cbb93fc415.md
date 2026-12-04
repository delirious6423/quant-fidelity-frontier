---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - quantization
  - xebit
  - xebit3
  - gptq
  - intel-xpu
  - xe-serve
  - vllm
  - qwen3.8
  - battlemage
---

# Qwen3.8-27B-XeBit3

> **Note on the Hugging Face "Model size" badge:** Hugging Face counts raw safetensors element shapes. Because `XeBit3` packs 3-bit weights into `int32` (`q_pack`), the Hub badge displays a fraction of the logical parameter count. This checkpoint contains the full **27B `Qwen3.8-27B`** weights.

**`XeBit3`** (`xebit3_g16/1`, `layout: xebit3_g16_v1`, `3.255 bpw` decoder precision) quantization of `Qwen3.8-27B` for Intel Arc Xe2 GPUs — supported natively by **[`SergiioB/xe-serve` (`v0.2.0+`)](https://github.com/SergiioB/xe-serve)** and **[`SergiioB/vllm-hf-int4-g16-xpu` (`v0.8.0+`)](https://github.com/SergiioB/vllm-hf-int4-g16-xpu)**.

## Architecture & Byte Integrity

- **496/496 decoder linears in `XeBit3` (`3.255 bpw`):** `9.23 GiB` decoder weights (`14.45 GiB` total GPU alloc at `max_seq=4096`, `16.20 GiB` at `max_seq=32768`, `17.67 GiB` at `32K + DFlash-2`).
- **Rotation & Packing:** `HadAutoNoPerm` (`had_seed=101`, `had_block=128` when `K % 128 == 0` else `64`), group size `16`, fail-closed `sign_sha256_by_k` verification.
- **Byte integrity:** `tensor_sha256_manifest.json` (SHA-256 `9ff0a11bba18927aa7665e72d7cbfcf8d292508149073cb41d9da5b1000aa10a`) hashes all `2,191` tensors (`496/496` packed pairs verified bit-exact roundtrip).

## 64-Layer Quality & Speed (`1× Intel Arc Pro B70`, 230 W)

True-causal 64-layer evaluation against BF16 (see `xebit3_qwen38_64l_results.json`):
- **WT2 KL:** `0.06524` (`PPL 8.330`, `89.43%` Top-1)
- **Code KL:** `0.32447` (`PPL 2.825`, `86.06%` Top-1)
- **`xe-serve v0.2.0` (`1× B70`, `T=1.0, p=0.95, k=20`, 512 tok):** `30.5 tok/s` serial · **`145.6 tok/s`** Code (`--no-think`, `+ DFlash-2`) · **`109.2 tok/s`** Math (Think ON, `+ DFlash-2`) · `64.4 tok/s` Explain.
- **Parity:** AOT (`bmg_g31`) vs `--force-spirv` logit parity `max_abs_diff = 0.00000000` (`n=248,320`); greedy `--dpas-m1` vs `--dflash2` `ndiff = 0`.

> **VRAM note:** Recommended for **24–32 GB Intel Arc GPUs (`Arc Pro B60 / B65 / B70`)** for maximum KV headroom. Standalone `@ 4K` (`14.45 GiB` + `1.00 GiB` reserve = `15.45 GiB`) is borderline on 16 GB `Arc Pro B50` depending on OS-reported usable VRAM. Live hardware verification was performed on 1× Intel Arc Pro B70 (32 GB, `bmg_g31`).

## Quick Start

### Option 1: `xe-serve` (`v0.2.0+`, Native C++20 — Fastest, Single Binary, + `DFlash-2`)

**Requirements:** Linux with Intel GPU compute runtime (`intel-level-zero-gpu` / `libze-dev`), `cmake >= 3.20`, `g++` (C++20), and the Hugging Face CLI (`pip install -U huggingface_hub` if `hf` is not installed). `./install.sh` automatically compiles or downloads the SHA-256-verified 0-spill Xe2 kernel pack (`bmg_g21`, `bmg_g31`, and `.spv`) and builds `./build/xe-serve`.

```bash
# 1. Clone and install xe-serve
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh

# 2. Download Qwen3.8-27B-XeBit3 + optional DFlash-2 speculative drafter
hf download SergiioB/Qwen3.8-27B-XeBit3 --local-dir ./models/qwen38-xebit3
hf download SergiioB/Qwen3.8-27B-DFlash2-XeBit4 --local-dir ./models/qwen38-dflash2

# 3a. Serve with DFlash-2 + C-INT4 32K draft lm_head (145.6 tok/s Code --no-think, 109.2 tok/s Math on 1× B70)
./build/xe-serve serve \
  --model ./models/qwen38-xebit3 \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --max-seq 32768 \
  --port 8000

# 3b. Or serve standalone without a drafter (30.5 tok/s serial on 1× B70)
# ./build/xe-serve serve --model ./models/qwen38-xebit3 --max-seq 32768 --port 8000
```

Test the running OpenAI-compatible API with `curl`:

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
hf download SergiioB/Qwen3.8-27B-XeBit3 --local-dir ./models/qwen38-xebit3

# 3. Serve with native Level-Zero XeBit3 kernels
HF_INT4_G16_BACKEND=native \
vllm serve ./models/qwen38-xebit3 \
  --quantization xebit3 \
  --served-model-name default \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --max-num-seqs 96 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
```

To verify every tensor SHA-256 and bit-exact pack/unpack roundtrip against `tensor_sha256_manifest.json`:

```bash
python3 -m hf_int4_g16_xpu.tensor_manifest ./models/qwen38-xebit3 --pack-unpack
```
