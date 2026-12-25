---
library_name: transformers
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: image-text-to-text
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: asf0
tags:
- compressed-tensors
- w4a16
- w8a16
- gsq-rco
- kl-qad
- moe
- vllm
- multimodal
---

# gemma-4-26B-A4B-it-GSQ-W4A16

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`30L`, `128` routed experts + shared MLP, hybrid sliding/global attention). Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops, fits comfortably inside a **24 GB GPU** (**18.23 GiB** VRAM vs `49.26 GiB` BF16 / `26.18 GiB` FP8), preserves full **vision/image** weights in BF16, **nearly matches official FP8 on BOS-KLD (`0.4759` vs FP8 `0.4546`, `-48.7%` lower KLD than AWQ-4bit `0.9274`)**, and **beats BF16 on paired GSM8K (`242/250 = 96.8%` vs `240/250 = 96.0%`, `p = 0.625`)**.

## Quantization Method (MoE v4)

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` `g=32` + `uint8b128` `g=128` + `uint8b128` `g=64`, zero custom kernels required).
- **100% High-Precision Dense Backbone (`W8A16-g128` + BF16):** Promotes all 180 128-aligned dense projections (`qkv_proj` including `k_eq_v=True` global layers, `o_proj`, shared `gate_up_proj`) to **`W8A16-g128`**, and keeps all **30 non-128-aligned shared `mlp.down_proj` layers (`intermediate_size = 2112`)** untouched in **BF16** (`+0.36 GiB`).
- **Stage 1 — 256-Sequence SwiGLU-Smoothed Dynamic-H GPTQ (`W4A16-g32`):** All `30 × 128` routed MoE experts are calibrated over 256 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia) with per-layer SwiGLU `up`/`down` diagonal smoothing, quantized-`gate_up` `H_dn` accumulation, Empirical Bayes shrinkage Hessians, static-group dynamic Hessian-weighted scales, and full `[-8, 7]` symmetric `uint4b8` range.
- **Stage 2 — Variance-Normalized MoE Layer RCO:** Ranks every MoE layer by variance-normalized relative output error (`mse / var(y)`) and promotes the **5 most sensitive MoE layers (`L24–L28`, `640` experts)** to **`W8A16-g64`** (`moe_intermediate_size = 704` aligns cleanly to `g=64`).
- **Stage 3 — End-to-End Exact Tail-Bin KL-QAD:** With discrete integer grids frozen, all dense scales, RMSNorm weights, and rank-4 factorized routed-expert scales across all 3,840 experts are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs **plus an explicit residual tail-probability bin** (`p_tail * log(p_tail / q_tail)`), then folded directly into standard BF16 `weight_scale` tensors at export (zero extra bytes).
- **Untouched in BF16:** `vision_tower`, `embed_vision`, `embed_tokens`, `lm_head`, shared `mlp.down_proj`, and MoE `router`.

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>` against true BF16, plus paired greedy GSM8K `n=250`, thinking off):

| Checkpoint | Disk | VRAM (vLLM) | BOS-KLD @ 2k (↓) | p95 KLD (↓) | Top-1 vs BF16 (↑) | Paired GSM8K (`n=250`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-4-26B-A4B-it` (BF16 ref) | 49 GB | 49.26 GiB | `0.00000` | `0.000` | `100.0%` | `240/250 (96.0%)` |
| `gemma-4-26B-A4B-it-FP8-dynamic` | 27 GB | 26.18 GiB | `0.45458` | `2.421` | `78.50%` | `243/250 (97.2%)` |
| `gemma-4-26B-A4B-it-AWQ-4bit` | 17 GB | 17.55 GiB | `0.92744` | `4.343` | `68.98%` | `243/250 (97.2%)` |
| `GSQ-W4A16` (v1 baseline) | 16 GB | 15.48 GiB | `0.82642` | `3.236` | `63.54%` | `244/250 (97.6%)` |
| **`GSQ-W4A16` (MoE v4)** | **19.1 GB** | **18.23 GiB** | **`0.47592`** *(stock)* / **`0.47735`** *(strix)* | **`2.221`** *(strix)* | **`77.69%`** | **`242/250 (96.8%)`** |

- **Paired GSM8K (`n=250`):** **`242/250 (96.8%)`** — **ahead of true BF16 (`240/250`) with only 4 discordant problems** (`only BF16 = 1`, `only GSQ = 3`, exact two-sided McNemar **`p = 0.6250`**).
- **Near-FP8 fidelity at 4-bit footprint:** Cuts BOS-KLD by **`-48.7%`** and p95 tail error by **`-48.9%`** vs official AWQ-4bit while lifting top-1 agreement by **`+8.71 pts`** (`68.98% → 77.69%`, within `0.8 pts` of official FP8 `78.50%`)!

## Usage

### Upstream vLLM (NVIDIA 24 GB+ / AMD ROCm)

```bash
vllm serve asf0/gemma-4-26B-A4B-it-GSQ-W4A16 \
  --max-model-len 262144 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 64}'
```

For speculative decoding on any GPU, add:
```bash
--speculative-config '{"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 4}'
```

<details>
<summary>AMD Strix Halo (Radeon 8060S / libstrix) throughput & recipe</summary>

Measured on **AMD Strix Halo (Radeon 8060S)** with [`ghcr.io/asf0/strix-vllm:latest`](https://github.com/asf0/libstrix):
- **Plain (`depth=2048`):** **`43.0 tok/s`** decode (**`+61.7%`** vs stock vLLM `26.6`) / **`2,142 tok/s`** prefill (**`2.18×`** stock vLLM `982`).
- **Flags:** Add `--attention-backend=TRITON_ATTN --mm-encoder-attn-backend=TRITON_ATTN --kv-cache-dtype=int8_per_token_head`, `STRIX_LM_HEAD_W8=w4rescore`, and `STRIX_DRAFT_HEAD_W4=128`.

</details>

## License & Attribution

Base weights by Google DeepMind under **Apache 2.0** (`https://ai.google.dev/gemma/docs/gemma_4_license`). This quantized derivative inherits the upstream license.
