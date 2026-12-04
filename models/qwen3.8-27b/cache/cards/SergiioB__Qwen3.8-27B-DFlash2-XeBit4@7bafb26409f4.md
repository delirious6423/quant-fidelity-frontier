---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - speculative-decoding
  - dflash2
  - quantization
  - xebit
  - xebit4
  - hf-int4-g16
  - intel-xpu
  - xe-serve
  - qwen3.8
  - battlemage
---

# Qwen3.8-27B-DFlash2-XeBit4

Native **DFlash-2** (`K=7` parallel block drafter, 5 layers) quantized in **`XeBit4`** (`hf_int4_g16/1`, `xe2_dpas_native_v1`, `Had128NoPerm`, `had_seed=101`) for **[`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)** on Intel Arc Xe2 GPUs.

Also includes the optional **draft-only `C-INT4` 32K vocabulary `lm_head`** (`lm_head_hfg16_int4_k32768.safetensors`, `86 MB`) in the same repository so users get the complete speculative drafter in one download. Target verification always runs on the unmodified full-vocabulary target model (`XeBit4`, `XeBit3.6m`, or `XeBit3`) with exact Leviathan/Chen rejection sampling (`ndiff = 0` under greedy decoding).

## Included Files & SHA-256

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `model-hfg16-int4.safetensors` | 845 MB | `635c656977b2871fa872dd42042ceb9ba3b415154dd242dbf4494e3c0fc6bc63` | 5-layer DFlash-2 body (`XeBit4`, `G16`, `Had128NoPerm`) |
| `model-bf16-rest.safetensors` | 496 MB | `4ac0c38d62518e5bdd33b6c712b914805ef70c8101097dc19242c1e5613a5bc5` | Norms, embeddings, selector & FC weights (BF16) |
| `lm_head_hfg16_int4_k32768.safetensors` | 86 MB | `dc5ec3fd2e0319ca8ab70969b5320a35b6c60fa5e35d056fc460ac0e27fd1bef` | Draft-only 32K-vocab `C-INT4` `lm_head` (`--dflash2-lmhead`) |

## Quick Start with `xe-serve` (`v0.2.0+`)

**Requirements:** Linux with Intel GPU compute runtime (`intel-level-zero-gpu` / `libze-dev`), `cmake >= 3.20`, `g++` (C++20), and the Hugging Face CLI (`pip install -U huggingface_hub` if `hf` is not installed). `./install.sh` automatically compiles or fetches the SHA-256-verified 0-spill Xe2 kernel pack (`bmg_g21`, `bmg_g31`, and `.spv`) and builds `./build/xe-serve`.

```bash
# 1. Clone and install xe-serve (native C++20 Level-Zero engine, zero Python/Docker)
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh

# 2. Download this DFlash-2 + C-INT4 32K draft lm_head bundle
hf download SergiioB/Qwen3.8-27B-DFlash2-XeBit4 --local-dir ./models/qwen38-dflash2

# 3. Download one Qwen3.8-27B XeBit target model (pick one tier):
#    - XeBit3.6m (recommended sweet spot, 3.60 bpw, fastest):
hf download SergiioB/Qwen3.8-27B-XeBit3.6m --local-dir ./models/qwen38-xebit3.6m
#    - Or XeBit4 (highest quality, 4.26 bpw):
#      hf download SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ --local-dir ./models/qwen38-xebit4
#    - Or XeBit3 (most compact, 3.26 bpw):
#      hf download SergiioB/Qwen3.8-27B-XeBit3 --local-dir ./models/qwen38-xebit3

# 4. Serve on Intel Arc Pro B60 / B65 / B70 (OpenAI-compatible HTTP/SSE API)
./build/xe-serve serve \
  --model ./models/qwen38-xebit3.6m \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --max-seq 32768 \
  --port 8000
```

Test the running server with `curl` (or run a single-turn CLI chat directly):

```bash
# Streaming HTTP test (OpenAI-compatible)
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","stream":true,"max_tokens":256,"messages":[{"role":"user","content":"Write a Python binary search function."}]}'

# Or single-turn CLI chat (add --no-think for direct answers without <think>)
./build/xe-serve \
  --model ./models/qwen38-xebit3.6m \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --no-think --chat "Write a Python binary search function."
```

> **Context length (`--max-seq`):** Defaults to `32768` tokens; adjust `--max-seq` (e.g., `8192`, `16384`, `32768`, `65536`, `131072`) to fit your GPU VRAM — `xe-serve` checks the memory budget before allocating.
>
> **Linux GPU permissions:** If `./install.sh` warns about `/dev/dri/renderD128`, run `sudo usermod -aG render,video $USER && newgrp render`.
>
> **Note on `vLLM XPU`:** The format, quantization tooling, and `vLLM` plugin live in [`SergiioB/vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) (`v0.8.0+`, which includes DFlash-2 layer-offset loading and `C-INT4` draft head verification utilities). Full end-to-end speculative `DFlash-2` + `C-INT4` serving is currently native in **`xe-serve v0.2.0+`**.

## Measured Performance (`1× Intel Arc Pro B70`, 230 W, `xe-serve v0.2.0`)

Measured with `tests/bench_suite.py` (`T=1.0, top_p=0.95, top_k=20`, `512 tok`, `seed=42`, no presence penalty):

| Target Tier | Serial | `+ DFlash-2` Code (`--no-think`) | `+ DFlash-2` Math (Think ON) | `+ DFlash-2` Explain (Think ON) |
|---|---:|---:|---:|---:|
| [`SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) (`XeBit4`) | `30.5 tok/s` | **`145.2 tok/s`** | **`109.6 tok/s`** | `63.4 tok/s` |
| [`SergiioB/Qwen3.8-27B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) (`XeBit3.6m`) | `31.1 tok/s` | **`152.2 tok/s`** | **`107.1 tok/s`** | `56.7 tok/s` |
| [`SergiioB/Qwen3.8-27B-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) (`XeBit3`) | `30.5 tok/s` | **`145.6 tok/s`** | **`109.2 tok/s`** | `64.4 tok/s` |

- **Greedy exactness parity (128 tok):** Serial `--dpas-m1 --greedy` vs `--dflash2 --greedy` character-for-character identical (`ndiff = 0`) on both `XeBit4` and `XeBit3`.
- **Hardware scope:** Live-verified on 1× Intel Arc Pro B70 (32 GB, `bmg_g31`).
