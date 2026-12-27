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
  - 3bpw
  - deepseek-v41
---

# DeepSeek-V4.1-Flash-1017 — FITQ 1.0 SyAv All-40 3.0 bpw Routed-Expert Shards

This repository hosts **all 40/40 routed-expert layers (`L00–L39`, `190.50 GiB`, `15,360` experts)** of [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) quantized directly from DeepSeek's native MXFP4 weights to **uniform `3.0 bpw` FITQ 1.0 `SyAv` (`t3`, `Codebook=5`)**.

You can use these shards in **two ways**:
1. **Run all 40 layers as-is (`all40-t3`):** Pure `3.0 bpw` routed experts across the entire model (`0` native MXFP4 main layers, `190.50 GiB` routed weights) — already beats our v1 hybrid A4NX build on overall KL (`0.0359` vs `0.0378`) and crushes code KL (`0.0051`).
2. **Mix-and-match building blocks for any VRAM / KV budget:** Combine any subset of these `3.0 bpw` shards (`4.76 GiB`/layer) with DeepSeek's untouched native MXFP4 layers (`6.72 GiB`/layer) and/or our `2.5d3.0` shards (`4.24 GiB`/layer) in [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB) to hit your exact hardware sweet spot.

> **Important:** This repo contains **only the 40 FITQ routed-expert shards (`shards/L00..L39-fitq-t3.safetensors`)** plus metadata (`manifest.json`, `quantization_config.json`, `NOTICE.md`, `LICENSE`) — no redundant re-upload of DeepSeek's original weights. Pair these shards with DeepSeek's untouched FP8 dense/attention/shared/LM-head weights, MXFP4 DSpark MTP drafter (`L40–L42`), BF16 vision tower, tokenizer, and Engram tables (`shards 47–48`) from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (serving stack: [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb)).

## What's Inside

- **Shards:** `shards/L00-fitq-t3.safetensors` through `shards/L39-fitq-t3.safetensors` (`40` files, `204,547,054,640` bytes = `190.50 GiB`; `5,113,672,904` B for `L00–L09` and `5,113,677,520` B for `L10–L39`).
- **Format:** FITQ 1.0 `SyAv`, uniform `t3` (`3.0 bpw`) on `gate_proj` (`w1`), `up_proj` (`w3`), and `down_proj` (`w2`), full `1x` beam effort (`keep=128`), RHT (`max_block_in=128, max_block_out=128`) with pinned shared `gate_up` input signs (`suh`).
- **Packing & kernel dispatch:** Each projection carries int32 marker `1179210833` (`0x46495451`, `"FITQ"`) and packs both rotated-basis scale magnitude `|svh|` and post-H128 output signs `sign(svh)` into `svh = copysign(fp16(s_row), out_signs)` for `0 B` extra VRAM, dispatched by our `Codebook=5` `sm_80` INT8 Tensor Core kernels (`key 262`, `0` register spill bytes).
- **Verification (`manifest.json`):** `15,360 / 15,360` experts verified (`40/40` layers `PASS`, `0` bad experts, `0` non-finite values, max normative round-trip decode error `rt_decode_max_rel = 2.904e-07`).

## Live KL & KV Shootout (3× 80 GB `sm_80` TP3, `524,288` Context)

All layouts below were benchmarked live against the official DeepSeek-V4.1-Flash API on our 40-text top-100 logprob KL suite (`13,753` positions across code, prose, and technical text; `DSV41_MXFP4_DET=1`, `0` Xids). Mix-and-matching these `3.0 bpw` shards with `6` native MXFP4 layers and `20` `2.5d3.0` shards (**`hyb6mx-14t3`**) set a new overall quality record — beating `r1-fitq33` with statistical significance across **every single domain** (`All`, `Code`, `Tech`, and `Prose`) while hitting **`2.00×` concurrency at 524K context**:

| Layout | Mix (`MXFP4 / t3 / 2.5d3`) | Overall KL | Code KL | Tech KL | **Prose KL** | Top-1 (`Prose`) | NLL (`orig 0.1780`) | Misses | GPU KV (`@ 524K`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **`hyb6mx-14t3`** | `6 / 14 / 20` | **`0.0307`** | `0.0054` | **`0.0145`** | **`0.0777`** | **`96.8%` (`93.7%`)** | `0.2080` | **`57`** | `1.99 GiB` (`1,049,935` tok, `2.00×`) |
| `hyb6mx-dropL35` | `6 / 10 / 24` | `0.0324` | `0.0059` | `0.0153` | `0.0816` | `96.7%` (`93.7%`) | **`0.2077`** | `60` | **`2.69 GiB` (`1,421,093` tok, `2.71×`)** |
| `r1-fitq33` *(3x80GB v2)* | `7 / 6 / 27` | `0.0325` | `0.0062` | `0.0154` | `0.0816` | `96.6%` (`93.3%`) | `0.2081` | `67` | `2.56 GiB` (`1,344,302` tok, `2.56×`) |
| `hyb5mx-15t3` | `5 / 15 / 20` | `0.0325` | `0.0055` | `0.0154` | `0.0825` | `96.4%` (`93.2%`) | `0.2098` | `61` | `2.64 GiB` (`1,395,383` tok, `2.66×`) |
| `hyb6mx-10t3` *(drop L09)* | `6 / 10 / 24` | `0.0327` | `0.0058` | `0.0153` | `0.0830` | `96.6%` (`93.3%`) | `0.2092` | `61` | `2.68 GiB` (`1,409,200` tok, `2.69×`) |
| `hyb4mx-20t3` | `4 / 20 / 16` | `0.0328` | **`0.0051`** | `0.0149` | `0.0845` | `96.5%` (`93.0%`) | `0.2100` | `61` | `2.57 GiB` (`1,352,570` tok, `2.58×`) |
| **`all40-t3` *(this repo only)*** | **`0 / 40 / 0`** | **`0.0359`** | **`0.0051`** | `0.0158` | `0.0935` | `96.4%` (`92.9%`) | `0.2143` | `66` | `2.33 GiB` (`1,231,266` tok, `2.35×`) |
| `r1-all-tc` *(v1 A4NX)* | `7 / 0 / 33 A4NX` | `0.0378` | `0.0075` | `0.0187` | `0.0936` | `96.3%` (`92.9%`) | `0.2148` | `69` | `2.56 GiB` (`1,344,302` tok, `2.56×`) |

**Paired 95% bootstrap CI (`hyb6mx-14t3` vs `r1-fitq33`):**
- **All (40 texts):** `-0.001785` (`[-0.002824, -0.000928]`) — **`-5.5%` KL vs `r1-fitq33`**, **`-18.7%` KL vs v1 A4NX** (`-0.007045`, `[-0.010979, -0.003722]`)
- **Prose (12 texts):** `-0.003913` (`[-0.006567, -0.001557]`)
- **Code (16 texts):** `-0.000777` (`[-0.001046, -0.000535]`)
- **Tech (12 texts):** `-0.000881` (`[-0.001868, -0.000209]`)
- **Live verification on `hyb6mx-14t3` (3× 80 GB `sm_80` TP3):** bit-exact **`+0.000000`** KL repeat diff (`DSV41_MXFP4_DET=1`), **HumanEval `159/164` (`96.95%`, `396.4 tok/s`)** (up from `158/164`), 1u MIA decode **`374.7 / 280.0 / 183.9 tok/s`** (Labbench `374.4 / 332.2 / 189.7 tok/s`), 4u MIA per-user **`190.1 / 142.7 / 101.8 tok/s`**, 50K cold prefill **`1,799 tok/s`**, `256×256` PNG **`0.37 s`**, **`0` Xids**.

### Exact Layer Lists for Building Custom Hybrids

- **Champion `hyb6mx-14t3` (`0.0307` KL, `1.99 GiB` KV / `2.00×` @ 524K on 3× 80 GB):**
  - **Native MXFP4 (6):** `9, 24, 25, 26, 28, 29`
  - **FITQ `t3` 3.0 bpw (14, from this repo):** `21, 22, 23, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39`
  - **FITQ `2.5d3.0` (20, from `...-FITQ-3.0bpw-3x80GB`):** `0–8, 10–20`
- **High-KV `hyb6mx-dropL35` (`0.0324` KL, `2.69 GiB` KV / `2.71×` @ 524K on 3× 80 GB):**
  - **Native MXFP4 (6):** `9, 24, 25, 26, 28, 29`
  - **FITQ `t3` 3.0 bpw (10, from this repo):** `22, 27, 30, 31, 32, 35, 36, 37, 38, 39`
  - **FITQ `2.5d3.0` (24, from `...-FITQ-3.0bpw-3x80GB`):** `0–8, 10–21, 23, 33, 34`
- **Key layout findings from the shootout:**
  - **Keep `L09` in native MXFP4 if you have VRAM for MXFP4 layers:** despite a modest local layer-proxy score, `L09` acts as an early-layer prose anchor — moving `L09` to `t3` added `+0.0014` prose KL through 30 downstream residual layers.
  - **`L35` is nearly free to swap from MXFP4 → `t3`:** moving `L35` to `t3` freed `1.96 GiB` (almost four `2.5d3.0 → t3` upgrades) with zero prose penalty (`-0.00003` KL).
  - **Highest-return `2.5d3.0 → t3` upgrades (measured `proxy2` delta per layer):** `L30, L32, L31, L33, L23, L34, L21, L17, L11, L12, L18, L19, L10` (lowest return: `L00–L05`).

## How All 40 Shards Were Encoded

All 40 shards were encoded directly from DeepSeek-V4.1-Flash-1017's native `MXFP4` weights (`rev 1bae0e1088993b9b82de08f59de5be5a34e42170`, never re-quantized from `mul1` or A4NX) using **[Morrowmake/fitq](https://github.com/Morrowmake/fitq) (`ab9047b`, FITQ 1.0 `SyAv`)** plus our strictly lossless / bit-exact optimizations ([mattbelli/ds41-flash-3x80gb/encode/fitq](https://github.com/mattbelli/ds41-flash-3x80gb/tree/main/encode/fitq)):

- **Two-sided Fisher `H_out` + routed-blend `H_in` (all 40 layers):** Block-diagonal Fisher `H_out` computed over `128` rows of our 6-domain `calib-v2` corpus (code, prose/books, wiki/tech, math/reasoning, multilingual, web; zero 12-word overlap with the 40-text KL suite) via `fitq.convert.hout` (`--experts grouped_seq`, clamped SwiGLU `limit=10.0`, `--sums split`, deterministic cuBLAS), paired with `524,288` tokens/layer of exact routed-blend `H_in` (`expert_hessians(..., mode="blend", eps=0.01, N=2*D)`).
- **Lossless `--gate-up-only` + `--reuse-down` upgrade path:** For the `27` layers previously encoded at `t2p5dt3` (where `down_proj` was already quantized at full `1x` `t3` using the exact same `H_in`/`H_out` inputs), only `gate_proj` and `up_proj` (`w1/w3`) were re-encoded to `t3` and merged with the bit-exact `w2` (`down_proj`) tensors, producing byte-for-byte identical shards verified by round-trip decode (`rt_decode_max_rel <= 2.904e-07`). The remaining `13` layers (`9, 22, 24–29, 35–39`) were encoded end-to-end across all 3 projections.
- **Bit-exact encoder speedups:** 13× host-RAM reduction (packed GPU-LUT BF16 MXFP4 decode), bit-exact `pmfast32.cu` register-spill elimination (`sm_70` / `sm_80` / `sm_89`), exact `flip+chol+trsm` `hinv_chol`, batched 3D `Hop`, vectorized wavefront BMM, and FP64 FWHT rotations.

## Quick Assembly Note

To assemble an **all-40 `3.0 bpw`** checkpoint (or any custom hybrid):
1. Download the base non-routed files (FP8 dense shards, `L40–L42` MXFP4 MTP drafter, BF16 vision tower, tokenizer, Engram shards `47–48`, and whichever native MXFP4 routed layers you wish to keep) from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
2. Symlink the chosen `shards/L*-fitq-t3.safetensors` (and any `L*-fitq-t2p5dt3.safetensors` if building a hybrid) into your checkpoint directory, update `model.safetensors.index.json` to map each layer's routed expert tensors to its chosen shard, and list any untouched native MXFP4 layers in `quantization_config.json` → `"source_expert_layers"` (empty `[]` for `all40-t3`, or `[9, 24, 25, 26, 28, 29]` for `hyb6mx-14t3`).
3. Serve with [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) (`Codebook=5` FITQ `SyAv` INT8 Tensor Core kernels).

## Credits & Licence

MIT (same as the base model).
- **Base model:** DeepSeek's [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT).
- **FITQ 1.0 `SyAv` codebook & two-sided Fisher converter:** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0).
- **INT8 Tensor Core MoE serving kernel framework:** Alex Brandes's `a4nx` `sm_80` kernels (Apache-2.0), extended here with `Codebook=5` FITQ `SyAv` support.
- **Serving recipe:** [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) (built on GNmac-lab, Morrowmake, Alex Brandes, Curtis White, zebgop-ops, kaka86mm, HalfVulpes, vcruz305, turboderp, FlashInfer, and vLLM).
