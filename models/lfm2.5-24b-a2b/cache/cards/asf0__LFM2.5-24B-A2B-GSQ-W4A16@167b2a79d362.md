---
library_name: transformers
license: other
license_name: lfm1.0
license_link: LICENSE
pipeline_tag: text-generation
base_model: LiquidAI/LFM2.5-24B-A2B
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
---

# LFM2.5-24B-A2B-GSQ-W4A16

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`LiquidAI/LFM2.5-24B-A2B`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) (`40L`, `64` routed experts, hybrid short-conv + attention). Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops, fits comfortably inside a **16 GB GPU** (**14.84 GiB** VRAM vs `48.19 GiB` BF16 / `24.53 GiB` FP8), cuts BOS-KLD nearly in half vs v2 (**`0.0639` vs `0.1219`**, close to FP8 `0.0499`), eliminates top-20 over-sharpening (`top-20 mass Δ = -0.0009`), and **matches BF16 on paired greedy GSM8K (`184/250 = 73.6%` vs `183/250 = 73.2%`, `p = 1.000`)**.

## Quantization Method (MoE v4)

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` `g=32` + `uint8b128` `g=128`, zero custom kernels required).
- **100% `W8A16-g128` Dense Backbone:** All **106 dense linear projections** (short-conv `in_proj`/`out_proj`, attention `qkv_proj`/`out_proj`, and dense layers `0–1` MLP across all 40 layers) are promoted to symmetric `W8A16-g128`.
- **Stage 1 — 256-Sequence SwiGLU-Smoothed Dynamic-H GPTQ (`W4A16-g32`):** All `38 × 64` routed MoE experts (`w1`/`w3`/`w2`) are calibrated over 256 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia) with per-layer SwiGLU `up`/`down` diagonal smoothing, quantized-`gate_up` `H_dn` accumulation, Empirical Bayes shrinkage Hessians, static-group dynamic Hessian-weighted scales, and full `[-8, 7]` symmetric `uint4b8` range.
- **Stage 2 — Variance-Normalized MoE Layer RCO:** Ranks every MoE layer by variance-normalized relative output error (`mse / var(y)`) and promotes the **6 most sensitive MoE layers (`384` experts)** to **`W8A16-g128`**.
- **Stage 3 — End-to-End Exact Tail-Bin KL-QAD:** With discrete integer grids frozen, all dense scales, RMSNorm weights, and rank-4 factorized routed-expert scales across all 2,432 experts are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs **plus an explicit residual tail-probability bin** (`p_tail * log(p_tail / q_tail)` — eliminating v2's `+0.0118` top-20 over-sharpening), then folded directly into standard BF16 `weight_scale` tensors at export (zero extra bytes).
- **Untouched in BF16:** `embed_tokens`, `lm_head`, short-conv depthwise kernels (`short_conv.conv`), and MoE routers (`feed_forward.gate`).

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>` against true BF16, plus paired greedy GSM8K `n=250`):

| Checkpoint | Disk | VRAM (vLLM) | BOS-KLD @ 2k (↓) | p95 KLD (↓) | Top-1 (↑) | Top-20 Mass Δ | PPL vs BF16 (`5.917`) | Paired GSM8K (`n=250`, greedy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM2.5-24B-A2B` (BF16 ref) | 45 GB | 48.19 GiB | `0.00000` | `0.0000` | `100.0%` | `0.0000` | `5.917` | `183/250 (73.2%)` *(80.0% raw)* |
| `LFM2.5-24B-A2B-FP8` | 24 GB | 24.53 GiB | `0.04992` | `0.1688` | `90.51%` | `-0.0025` | `6.076 (+2.67%)` | — |
| `GSQ-W4A16` (MoE v2 baseline) | 13 GB | 13.57 GiB | `0.12185` | `0.4501` | `84.68%` | `+0.0118` | `5.513 (-6.83%)` | — |
| **`GSQ-W4A16` (MoE v4)** | **15.9 GB** | **14.84 GiB** | **`0.06390`** *(`0.06925` stock)* | **`0.2499`** | **`89.77%`** | **`-0.0009`** | **`5.749 (-2.84%)`** | **`184/250 (73.6%)`** *(79.6% raw)* |

- **Paired greedy GSM8K (`n=250`, `max_tokens=768`, exact `post-</think>` scoring):** **`184/250 (73.6%)`** vs true BF16 `183/250 (73.2%)` (`only BF16 = 29`, `only GSQ = 30`, exact two-sided McNemar **`p = 1.0000`**; full-text without `</think>` stripping: `199/250 = 79.6%` vs BF16 `200/250 = 80.0%`).
- **v4 vs v2:** Cuts BOS-KLD by **`-47.6%`** (`-52.9%` vs v1), cuts p95 tail error by **`-44.5%`**, lifts top-1 agreement by **`+5.09 pts`**, and drives calibration mass bias from `+0.0118` to **`-0.0009`**.

## Usage

### Upstream vLLM (NVIDIA 16 GB+ / AMD ROCm)

```bash
vllm serve asf0/LFM2.5-24B-A2B-GSQ-W4A16 \
  --max-model-len 131072 \
  --enable-auto-tool-choice \
  --tool-call-parser lfm2 \
  --reasoning-parser deepseek_r1 \
  --override-generation-config '{"temperature": 0.1, "top_k": 50, "repetition_penalty": 1.05}'
```

For speculative decoding on any GPU, add:
```bash
--speculative-config '{"method": "dspark", "model": "LiquidAI/LFM2.5-24B-A2B-DSpark", "num_speculative_tokens": 4}'
```

<details>
<summary>AMD Strix Halo (Radeon 8060S / libstrix) throughput & recipe</summary>

Measured on **AMD Strix Halo (Radeon 8060S)** with [`ghcr.io/asf0/strix-vllm:latest`](https://github.com/asf0/libstrix):
- **Plain (`depth=2048`):** **`54.3 tok/s`** decode (**`+44.0%`** vs stock vLLM `37.7`) / **`3,103 tok/s`** prefill (**`+63.4%`** vs stock vLLM `1,899`).
- **Flags:** Add `--attention-backend=TRITON_ATTN --kv-cache-dtype=int8_per_token_head`, `STRIX_LM_HEAD_W8=w4rescore`, and `STRIX_DRAFT_HEAD_W4=128`.

</details>

## License & Attribution

Base weights by Liquid AI under the **LFM Open License v1.0** (`LICENSE`). This quantized derivative inherits the upstream license.
