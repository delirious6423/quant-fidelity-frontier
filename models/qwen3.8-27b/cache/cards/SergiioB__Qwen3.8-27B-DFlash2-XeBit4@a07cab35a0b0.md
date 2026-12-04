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

## Usage with `xe-serve` (`v0.2.0+`)

```bash
# 1. Download drafter + C-INT4 draft lm_head (one repo)
hf download SergiioB/Qwen3.8-27B-DFlash2-XeBit4 --local-dir ./models/qwen38-dflash2

# 2. Download a Qwen3.8-27B XeBit target (XeBit4, XeBit3.6m, or XeBit3)
hf download SergiioB/Qwen3.8-27B-XeBit3.6m --local-dir ./models/qwen38-xebit3.6m

# 3. Serve on Intel Arc Pro B60 / B65 / B70
./build/xe-serve serve \
  --model ./models/qwen38-xebit3.6m \
  --dflash2 ./models/qwen38-dflash2 \
  --dflash2-lmhead ./models/qwen38-dflash2/lm_head_hfg16_int4_k32768.safetensors \
  --port 8000
```

## Measured Performance (`1× Intel Arc Pro B70`, 230 W, `xe-serve v0.2.0`)

Measured with `tests/bench_suite.py` (`T=1.0, top_p=0.95, top_k=20`, `512 tok`, `seed=42`, no presence penalty):

| Target Tier | Serial | `+ DFlash-2` Code (`--no-think`) | `+ DFlash-2` Math (Think ON) | `+ DFlash-2` Explain (Think ON) |
|---|---:|---:|---:|---:|
| [`SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) (`XeBit4`) | `30.5 tok/s` | **`145.2 tok/s`** | **`109.6 tok/s`** | `63.4 tok/s` |
| [`SergiioB/Qwen3.8-27B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) (`XeBit3.6m`) | `31.1 tok/s` | **`152.2 tok/s`** | **`107.1 tok/s`** | `56.7 tok/s` |
| [`SergiioB/Qwen3.8-27B-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) (`XeBit3`) | `30.5 tok/s` | **`145.6 tok/s`** | **`109.2 tok/s`** | `64.4 tok/s` |

- **Greedy exactness parity (128 tok):** Serial `--dpas-m1 --greedy` vs `--dflash2 --greedy` character-for-character identical (`ndiff = 0`) on both `XeBit4` and `XeBit3`.
- **Hardware scope:** Live-verified on 1× Intel Arc Pro B70 (32 GB, `bmg_g31`).
