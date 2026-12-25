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

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`LiquidAI/LFM2.5-24B-A2B`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) (`40L`, `64` routed experts, hybrid short-conv + attention). Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops, fits comfortably inside a **16 GB GPU** (**13.57 GiB** VRAM vs `48.19 GiB` BF16 / `24.53 GiB` FP8), achieves **`0.1219` BOS-KLD @ 2k (`84.68%` top-1)** vs BF16, and **beats both true BF16 (`52.0%`) and FP8 (`51.6%`) on paired GSM8K (`54.4%` post-`</think>`, `p = 0.377` vs BF16 / `p = 0.248` vs FP8; `79.6%` full-text)**.

## Quantization Method (MoE v2)

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` `g=32` + `uint8b128` `g=128`, zero custom kernels required).
- **Stage 1 — Block-wise GSQ + 256-Sequence Empirical Bayes Shrinkage Act-Order GPTQ:** Every dense linear across all 40 layers (short-conv `in_proj`/`out_proj`, attention `qkv_proj`/`out_proj`, and dense layers `0–1` MLP) is calibrated with 150 steps of differentiable straight-through Gradient-Steered Quantization (`W4A16-g32`, `lr=0.03`) over 64 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia). All `38 × 64` routed MoE experts (`w1`/`w3`/`w2`) are calibrated over **256 sequences** with Empirical Bayes shrinkage Hessians (`gate_up_proj` shrunk toward full-rank layer-average $\bar{H}_{\text{gu}}$ with $\lambda = 0.5H$; `down_proj` shrunk toward scaled identity $\bar{v}_{\text{dn}}I$ with $\lambda = 0.25I$; adaptive damping) via Cholesky **Act-Order GPTQ (`W4A16-g32`)**.
- **Stage 2 — Sensitivity-Guided RCO:** Promotes the top **15%** extra-byte budget (**33 dense linear projections**) to **`W8A16-g128`** atomically along vLLM's fused-module boundaries.
- **Stage 3 — End-to-End Dense + Routed-Expert Factorized-Scale & RMSNorm KL-QAD:** With discrete integer grids frozen, all dense scales, RMSNorm weights, and low-DOF factorized routed-expert scales (`d_row[E, N, 1] + d_col[E, 1, G]`) across all 2,432 experts are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs (256 × 1024-token sequences; lowest validation KL snapshot restored), then folded directly into standard BF16 `weight_scale` tensors at export (zero extra bytes).
- **Untouched in BF16:** `embed_tokens`, `lm_head`, short-conv depthwise kernels (`short_conv.conv`), and MoE routers (`feed_forward.gate`).

## Accuracy & Verification

Evaluated on stock vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>` against true BF16, plus greedy GSM8K `n=250`):

| Checkpoint | Disk | VRAM (stock vLLM) | BOS-KLD @ 2k (↓) | p95 KLD (↓) | Top-1 (↑) | PPL vs BF16 (`5.917`) | Paired GSM8K (`n=250`, post-`</think>`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM2.5-24B-A2B` (BF16 ref) | 45 GB | 48.19 GiB | `0.00000` | `0.0000` | `100.0%` | `5.917` | `130/250 (52.0%)` |
| `LFM2.5-24B-A2B-FP8` | 24 GB | 24.53 GiB | `0.04992` | `0.1815` | `91.22%` | `6.076 (+2.67%)` | `129/250 (51.6%)` |
| **`GSQ-W4A16` (MoE v2)** | **13 GB** | **13.57 GiB** | **`0.12185`** | **`0.4501`** | **`84.68%`** | **`5.513 (-6.83%)`** | **`136/250 (54.4%)`** *(79.6% full-text)* |

- **Paired GSM8K (`n=250`, `max_tokens=768`, exact `post-</think>` parser):** **`136/250 (54.4%)`** — ahead of both **true BF16 (`130/250 = 52.0%`, `bf16_only=13, gsq_only=19`, `McNemar p = 0.377`)** and **FP8 (`129/250 = 51.6%`, `fp8_only=10, gsq_only=17`, `McNemar p = 0.248`)**. Scoring the full generated output without `</think>` truncation reaches **`199/250 (79.6%)`**.
- **MoE v2 vs v1:** Cuts BOS-KLD by **`-12.1%`** (`0.1386 → 0.1219`) and lifts top-1 agreement by **`+1.26 pts`** (`83.42% → 84.68%`).
- **End-to-end serving checks:** Text, long prefill, `lfm2` tool calling, and `deepseek_r1` reasoning parser supported out of the box.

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
- **Plain (`depth=2048`):** stock vLLM **`49.58 tok/s`** decode (`+22%` vs stock BF16 `40.62`); `libstrix` **`3,429 tok/s`** prefill (`+56%` vs stock `2,201`).
- **Served DSpark (`SPEC_TOKENS=4`, `int8` KV, `w4rescore` LM head):** **`61.7 tok/s`** (`c=1`) / **`124.2 tok/s`** (`c=4`), **`3.07 / 3.14 tok/step`**.
- **Memory (`GPU_UTIL=0.80`):** `14.36 GiB` weights (incl. DSpark + `w4rescore`), `83.16 GiB` `int8` KV (`5.43M` tokens, `41.46×` @ 131k).
- **Flags:** Add `--attention-backend=TRITON_ATTN --kv-cache-dtype=int8_per_token_head`, `STRIX_LM_HEAD_W8=w4rescore`, and `STRIX_DRAFT_HEAD_W4=128`.

</details>

## License & Attribution

Base weights by Liquid AI under the **LFM Open License v1.0** (`LICENSE`). This quantized derivative inherits the upstream license.
