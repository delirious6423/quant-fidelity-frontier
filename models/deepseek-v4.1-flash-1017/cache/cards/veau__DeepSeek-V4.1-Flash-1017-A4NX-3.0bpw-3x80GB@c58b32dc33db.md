---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - exl3
  - a4nx
  - moe
  - cmp-170hx
  - deepseek-v41
---

# DeepSeek-V4.1-Flash-1017 — A4NX 3.0 bpw Hybrid Delta Pack (3× 80 GB CMP 170HX)

This repository hosts the **33 custom A4NX routed-expert shards (`142.92 GiB`)** for serving
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on **three 80 GB unlocked/flashed NVIDIA CMP 170HX cards** in **TP3** using our serving recipe:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb).

> **Important:** This repo contains **only the 33 custom A4NX routed-expert layers** (no redundant re-upload of DeepSeek's original weights). Run `./tools/download.sh` from [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) to fetch these shards alongside DeepSeek's original FP8 dense weights, 7 native MXFP4 layers, MXFP4 DSpark drafter, BF16 vision tower, and Engram tables, and assemble the zero-copy hybrid checkpoint automatically.

## What's in the Full Hybrid Pack (`r1-all-tc`)

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**; **~2.99 bpw** average across all 40 routed-expert layers including MXFP4 E8M0 scales):

| Layers | Count | Source | Format | Effective bpw |
|---|---:|---|---|---:|
| `9, 24, 25, 26, 28, 29, 35` | 7 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native MXFP4** (untouched) | `4.25` |
| `22, 27, 36, 37, 38, 39` | 6 | **This repo** (`shards/L*-3.0.safetensors`) | **A4NX `3.0`** (uniform) | `3.00` |
| `0–8, 10–21, 23, 30–34` | 27 | **This repo** (`shards/L*-2.5d3.0.safetensors`) | **A4NX `2.5d3.0`** (`w1/w3 @ 2.5`, `w2 @ 3.0`) | `2.67` |
| MTP / DSpark drafter (`40–42`) | 3 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native MXFP4** (untouched) | `4.25` |
| Dense (attn, MLA, indexer, shared, head) | all | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native FP8** (32×32 UE8M0) | `8.0+` |
| Vision tower & aligner | — | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **BF16** (host-offloaded at runtime) | `16.0` |
| Engram tables (shards 47–48) | — | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | Streamed from NVMe (`189 GiB`) | — |

The 27 split-projection `2.5d3.0` layers place `2.5 bpw` on gate (`w1`) and up (`w3`) and `3.0 bpw` on down (`w2`), served via our `ext-mix` extension (`Family<5120, 768, 5, 10, 64|8, 4, 6>`, key `229`) on Alex Brandes's A4NX INT8 Tensor Core kernels.

## How the 33 Shards Were Encoded

- **Source:** Dequantized directly from DeepSeek-V4.1-Flash-1017's original `MXFP4` weights (`E2M1 + E8M0`), never re-quantized from a `mul1` pack.
- **Codebook & encoder:** Alex Brandes's [A4NX](https://github.com/AlexBrandes/exllamav3/tree/a4nx) trellis codebook (`0x83DCD12D`, `L = 32 − KV`, `EXL3_Q4N_BEAM=128`, `EXL3_Q4N_SCALE_BEAM=16`, `apply_out_scales=True`) patched with an order-independent ballot scan (`Q4N_DETERMINISTIC=1`) for bit-exact repeatability across runs and resumes.
- **Calibration:** 250 × 2,048 rows (`512,000` tokens) from `exllamav3`'s diverse default corpus (`c4`, `code`, `multilingual`, `technical`, `wiki`, `tiny`, `random`), zero 12-word overlap with our 40-text KL evaluation suite. Gate/up use each layer's full 512K-token Hessian; down uses per-expert `a^T a` over 64,000 rows through each expert's original MXFP4 gate/up (`swiglu_limit=10.0`).
- **Verification:** All `33 × 384 = 12,672` encoded experts were independently reconstructed and verified on `12,288` held-out activations against original MXFP4 (`0` bad experts, `0` non-finite values; per-layer summaries in `manifest.json`).

## Measured Quality & Speed (3× 80 GB CMP 170HX, TP3)

Measured with [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) on 3× 80 GB flashed/unlocked CMP 170HX cards (`126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P on; `524,288` context, `1,344,302`-token KV pool, `71.53 GiB` weights/card, `0` Xids). Stock 74-SM / 170–180 W cards will scale accordingly.

| Metric | Result |
|---|---:|
| **KL vs official API** (40 texts, 13,753 pos, top-100 logprobs) | **`0.0378`** (`code 0.0075`, `prose 0.0936`, `tech 0.0187`) |
| **Top-1 agreement vs official API** | **`96.3%`** (`code 98.9%`, `prose 92.9%`, `tech 96.5%`) |
| **Run-to-run KL repeat** (`DSV41_MXFP4_DET=1`) | **`+0.000000`** (bit-exact) |
| **HumanEval** (164 problems, greedy, thinking off) | **`96.34%`** (`158/164`) |
| **Decode 1 user** (MIA: structured / code / prose) | **`375.3 / 283.6 / 188.6 tok/s`** |
| **Decode 1 user** (Labbench 400-tok: structured / code / prose) | **`376.3 / 352.9 / 190.7 tok/s`** |
| **Decode 4 users** (MIA aggregate: structured / code / prose) | **`644.6 / 387.4 / 380.1 tok/s`** (`183.5 / 138.8 / 103.9` per user) |
| **Prefill 50K cold** (median of 3) | **`2,000 tok/s`** |
| **Mixed 1 decode + 50K prefill** | **`110.7 tok/s`** decode + **`658 tok/s`** read (max pause `0.28 s`) |

## Credits & Licence

MIT (same as the base model).
- **Base model:** DeepSeek's `deepseek-ai/DeepSeek-V4.1-Flash-1017` (MIT).
- **A4NX codebook & encoder:** Alex Brandes's `a4nx` branch of `exllamav3` (MIT) and sm_80 A4NX kernels (Apache-2.0).
- **EXL3 framework:** turboderp's `exllamav3` (MIT).
- **Serving recipe:** [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) (built on GNmac-lab, Morrowmake, Curtis White, zebgop-ops, kaka86mm, HalfVulpes, vcruz305, FlashInfer, and vLLM).
