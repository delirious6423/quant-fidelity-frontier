---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - fitq
  - exl3
  - syav
  - moe
  - cmp-170hx
  - deepseek-v41
---

# DeepSeek-V4.1-Flash-1017 — FITQ 1.0 SyAv 3.0 bpw Hybrid Delta Pack (3× 80 GB CMP 170HX)

This repository hosts the **33 custom FITQ 1.0 `SyAv` routed-expert shards (`142.92 GiB`)** for serving
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on **three 80 GB unlocked/flashed NVIDIA CMP 170HX cards** in **TP3** using our serving recipe:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb).

Compared to our v1 A4NX delta pack ([Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)), these FITQ 1.0 `SyAv` shards occupy **strictly identical bytes (`+0.000 MiB` VRAM, `1,344,302` KV tokens preserved)** while cutting 40-text API KL divergence by **`-13.9%`** (`0.0378 → 0.0325`, statistically significant across every domain) and cutting the excess NLL gap to original MXFP4 by **`-18.2%`** (`0.0368 → 0.0301`).

> **Important:** This repo contains **only the 33 custom FITQ routed-expert layers** (no redundant re-upload of DeepSeek's original weights). Run `./tools/download.sh` from [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) to fetch these shards alongside DeepSeek's original FP8 dense weights, 7 native MXFP4 layers, MXFP4 DSpark drafter, BF16 vision tower, and Engram tables, and assemble the zero-copy hybrid checkpoint automatically.

## What's in the Full Hybrid Pack (`r1-fitq33`)

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**; **~2.99 bpw** average across all 40 routed-expert layers including MXFP4 E8M0 scales):

| Layers | Count | Source | Format | Effective bpw |
|---|---:|---|---|---:|
| `9, 24, 25, 26, 28, 29, 35` | 7 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native MXFP4** (untouched) | `4.25` |
| `22, 27, 36, 37, 38, 39` | 6 | **This repo** (`shards/L*-fitq-t3.safetensors`) | **FITQ 1.0 `SyAv` `t3`** (uniform `3.0`, `keep=128`) | `3.00` |
| `0–8, 10–21, 23, 30–34` | 27 | **This repo** (`shards/L*-fitq-t2p5dt3.safetensors`) | **FITQ 1.0 `SyAv` `t2p5dt3`** (`w1/w3 @ 2.5` `keep=512`, `w2 @ 3.0` `keep=128`) | `2.67` |
| MTP / DSpark drafter (`40–42`) | 3 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native MXFP4** (untouched) | `4.25` |
| Dense (attn, MLA, indexer, shared, head) | all | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Native FP8** (32×32 UE8M0) | `8.0+` |
| Vision tower & aligner | — | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | **BF16** (host-offloaded at runtime) | `16.0` |
| Engram tables (shards 47–48) | — | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | Streamed from NVMe (`189 GiB`) | — |

Each projection carries int32 marker `1179210833` (`0x46495451`, `"FITQ"`) and packs both rotated-basis scale magnitude `|svh|` and post-H128 output signs `sign(svh)` into `svh = copysign(fp16(s_row), out_signs)` for `0 B` extra VRAM, dispatched by our `Codebook=5` `sm_80` INT8 Tensor Core kernels (`key 262` for `t3`, `key 357` for `t2p5dt3`, `88/88` kernels with `0` spill bytes).

## How the 33 Shards Were Encoded (Morrowmake `fitq` + Our Lossless Optimizations)

These shards were encoded directly from DeepSeek-V4.1-Flash-1017's original `MXFP4` weights (`E2M1 + E8M0`, never re-quantized from `mul1` or A4NX) using **[Morrowmake/fitq](https://github.com/Morrowmake/fitq) (`ab9047b`, FITQ 1.0 `SyAv`)** as the base converter, extended with our own **strictly lossless / bit-exact speed and memory optimizations** (full code & patch in [mattbelli/ds41-flash-3x80gb/encode/fitq](https://github.com/mattbelli/ds41-flash-3x80gb/tree/main/encode/fitq)):

- **Two-sided Fisher `H_out` + routed-blend `H_in`:** All 40 layers' block-diagonal Fisher `H_out` computed over `128` rows of our 6-domain `calib-v2` corpus (code, prose/books, wiki/tech, math/reasoning, multilingual, web; zero 12-word overlap with the 40-text KL suite) via `fitq.convert.hout` (`--experts grouped_seq`, clamped SwiGLU `limit=10.0`, `--sums split`, deterministic cuBLAS), paired with `524,288` tokens/layer of exact routed-blend `H_in` (`expert_hessians(..., mode="blend", eps=0.01, N=2*D)`).
- **Full `1x` beam effort (no shortcuts):** `t2p5` gate/up at `keep=512`, `t3` at `keep=128`, RHT (`max_block_in=128, max_block_out=128`) with pinned shared `gate_up` input signs (`suh`), and zero-VRAM `svh = copysign(fp16(s_row), out_signs)` packing.
- **What we added on top of `Morrowmake/fitq` (`1.44×` CMP 170HX, `1.87×` Tesla V100, 100% lossless):**
  - **13× host-RAM cut (`deepseek_v41.py`):** Replaced CPU FP32 MXFP4 decoding (`108.8 GiB`/rank) with packed GPU-LUT BF16 dequantization (`8.32 GiB`/rank, `torch.equal == True`).
  - **Bit-exact `pmfast32.cu` register-spill removal:** Eliminated `160 B / 596 B` (`sm_70`) and `100 B / 292 B` (`sm_80`) local-memory spills in `syav_fwd_2b`, added `KS=10` 8-slot / `KS=12` 1-slot uniform SMEM broadcast + direct multi-entry passes, removed the inner-loop `volatile` barrier, and added adaptive `BUF=1024/2048` + 4-block/SM `NT=256` launch (**`1.92×`** V100 `t2p5`, **`1.59×`** V100 `t3`, **`1.23×`** CMP `t2p5`, **`1.16×`** CMP `t3`, `BIT_EXACT=True` vs `pm_viterbi`).
  - **Exact Cholesky, FWHT & V100 Tensor Core Gram:** Exact `solve_triangular(cholesky(H.flip(0,1)), I).flip(0,1)` `hinv_chol` (`4.25e-14` err, `~2×` faster), batched 3D `Hop` (`5.2×`), vectorized wavefront BMM, FP64 FWHT rotations (`max_diff=0.0`), GPU MXFP4 decode + stream packing, and zero-copy `cublasGemmEx(FP16→FP32)` Gram on V100 (`6.37×` faster with `|x|>32768` FP32 guard).
  - **End-to-end speedup (`2.5d3.0`, 16-expert block, full `keep=512/128`):** CMP 170HX `264.6 → 183.5 s` (`1.44×`, `~1h 04m–1h 13m`/layer); Tesla V100 `530.0 → 283.6 s` (`1.87×`, `~1h 53m`/layer) — cutting the 19-layer 5-GPU wave from `~8h 30m → 5h 52m` at verified parity (`proxy2_gu 0.015345–0.015347` vs `0.015348`).
- **Verification:** Normative round-trip decode checked on every block (`rt_max <= 2.9e-7`); all `33 × 384 = 12,672` encoded experts verified on held-out activations (`0` bad experts, `0` non-finite values; per-layer stats in `manifest.json`).

## Measured Quality & Speed (3× 80 GB CMP 170HX, TP3)

Measured with [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) on 3× 80 GB flashed/unlocked CMP 170HX cards (`126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P on; `524,288` context, `1,344,302`-token KV pool, `71.53 GiB` weights/card, `0` Xids).

| Metric | `r1-fitq33` (This Repo) | v1 `r1-all-tc` (A4NX) |
|---|---:|---:|
| **KL vs official API** (40 texts, 13,753 pos, top-100) | **`0.0325`** (`-13.9%` sig) | `0.0378` |
| **Domain KL** (`code / prose / tech`) | **`0.0062 / 0.0816 / 0.0154`** | `0.0075 / 0.0936 / 0.0187` |
| **Top-1 agreement / NLL** (`orig 0.1780`) | **`96.6%` / `0.2081`** | `96.3%` / `0.2148` |
| **Run-to-run KL repeat** (`DSV41_MXFP4_DET=1`) | **`+0.000000`** (bit-exact) | `+0.000000` |
| **HumanEval** (164 problems, greedy, thinking off) | **`96.34%`** (`158/164`) | `96.34%` (`158/164`) |
| **Decode 1 user** (MIA: structured / code / prose) | **`375.0 / 278.2 / 185.3 tok/s`** | `375.3 / 283.6 / 188.6 tok/s` |
| **Decode 1 user** (Labbench 400-tok: struct / code / prose) | **`373.7 / 341.7 / 180.0 tok/s`** | `376.3 / 352.9 / 190.7 tok/s` |
| **Decode 4 users** (MIA agg: structured / code / prose) | **`646.6 / 347.3 / 361.5 tok/s`** | `644.6 / 387.4 / 380.1 tok/s` |
| **Prefill 50K cold** (median of 3) | **`1,892 tok/s`** | `2,000 tok/s` |
| **Mixed 1 decode + 50K prefill** (`mixtest`) | **`114.6 tok/s`** + **`666 tok/s`** read | `110.7 tok/s` + `658 tok/s` read |
| **Multimodal image check** (`256×256` PNG) | **Pass (`0.37 s`)** | Pass (`0.42 s`) |

## Credits & Licence

MIT (same as the base model).
- **Base model:** DeepSeek's `deepseek-ai/DeepSeek-V4.1-Flash-1017` (MIT).
- **FITQ 1.0 `SyAv` codebook & two-sided Fisher converter:** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0).
- **INT8 Tensor Core MoE serving kernel framework:** Alex Brandes's `a4nx` `sm_80` kernels (Apache-2.0), extended here with `Codebook=5` FITQ `SyAv` support.
- **Serving recipe:** [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) (built on GNmac-lab, Morrowmake, Alex Brandes, Curtis White, zebgop-ops, kaka86mm, HalfVulpes, vcruz305, turboderp, FlashInfer, and vLLM).
