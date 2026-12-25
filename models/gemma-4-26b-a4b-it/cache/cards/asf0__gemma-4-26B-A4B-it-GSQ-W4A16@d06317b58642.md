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

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`30L`, `128` routed experts + shared MLP, hybrid sliding/global attention). Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops, fits comfortably inside a **16–24 GB GPU** (**15.48 GiB** text-only, smaller than AWQ-4bit), preserves full **vision/image** weights in BF16, cuts KLD by **-12.9%** (`-29.3%` p95) vs AWQ-4bit, and matches both FP8 and AWQ-4bit on paired GSM8K (**`96.8%`**, `p = 1.000`).

## Quantization Method (MoE v2)

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` `g=32` + `uint8b128` `g=128`, zero custom kernels required).
- **Stage 1 — Block-wise GSQ + 256-Sequence Empirical Bayes Shrinkage Act-Order GPTQ:** Every dense text linear across all 30 layers (`qkv_proj`, `o_proj`, shared `gate_up_proj`/`down_proj`) is calibrated with 150 steps of differentiable straight-through Gradient-Steered Quantization (`W4A16-g32`, `lr=0.03`) over 64 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia). All `30 × 128` routed MoE experts are calibrated over **256 sequences** with Empirical Bayes shrinkage Hessians (`gate_up_proj` shrunk toward full-rank layer-average $\bar{H}_{\text{gu}}$ with $\lambda = 0.5H$; `down_proj` shrunk toward scaled identity $\bar{v}_{\text{dn}}I$ with $\lambda = 0.25I$; adaptive damping) via Cholesky **Act-Order GPTQ (`W4A16-g32`)**.
- **Stage 2 — Sensitivity-Guided RCO:** Promotes the top **15%** extra-byte budget (**19 dense linear projections**) to **`W8A16-g128`**, keeping `qkv_proj` (including `k_eq_v=True` global layers) and `gate_up_proj` fused.
- **Stage 3 — End-to-End Dense + Routed-Expert Factorized-Scale & RMSNorm KL-QAD:** With discrete integer grids frozen, all dense scales, RMSNorm weights, and low-DOF factorized routed-expert scales (`d_row[E, N, 1] + d_col[E, 1, G]`) across all 3,840 experts are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs (256 × 1024-token sequences; lowest validation KL snapshot restored), then folded directly into standard BF16 `weight_scale` tensors at export (zero extra bytes).
- **Untouched in BF16:** `vision_tower`, `embed_vision`, `embed_tokens`, `lm_head`, and MoE `router`.

## Accuracy & Verification

Evaluated on stock vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>`, paired greedy GSM8K `n=250`, thinking off):

| Checkpoint | Disk | VRAM (stock vLLM) | BOS-KLD @ 2k (↓) | p95 KLD (↓) | Top-1 (↑) | Paired GSM8K (`n=250`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-4-26B-A4B-it` (BF16 ref) | 49 GB | 49.26 GiB | `0.00000` | `0.000` | `100.0%` | `240/250 (96.0%)` |
| `gemma-4-26B-A4B-it-FP8-dynamic` | 27 GB | 26.18 GiB | `0.45458` | `2.421` | `76.73%` | `243/250 (97.2%)` |
| `gemma-4-26B-A4B-it-AWQ-4bit` | 17 GB | 17.55 GiB | `0.92744` | `4.343` | `64.63%` | `243/250 (97.2%)` |
| **`GSQ-W4A16` (MoE v2)** | **16 GB** | **15.48 GiB** | **`0.80783` (-12.9%)** | **`3.072` (-29.3%)** | **`65.99%`** | **`242/250 (96.8%)`** |

- **Paired GSM8K (`n=250`):** **`242/250 (96.8%)`** — **ahead of true BF16 (`240/250`) with `0` regressions** (`bf16_only=0, gsq_only=2`, **`p = 0.500`**), and statistically identical to both FP8 (`243/250`, `only FP8 = 2`, `only GSQ = 1`, **`p = 1.000`**) and AWQ-4bit (`243/250`, `only AWQ = 3`, `only GSQ = 2`, **`p = 1.000`**).
- **Smaller than AWQ-4bit (`16 GB` vs `17 GB`)** while cutting mean BOS-KLD by **-12.9%** and p95 tail error by **-29.3%**.

## Usage

### Upstream vLLM (NVIDIA 16–24 GB+ / AMD ROCm)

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

Measured on **AMD Strix Halo (Radeon 8060S)** with [`ghcr.io/asf0/strix-vllm:latest`](https://github.com/asf0/libstrix) (`moe_w4a16_decode` on automatically):
- **Plain (`depth=2048`):** **`56.50 tok/s`** decode (`2.44×` BF16 `23.16`, `+27.5%` vs FP8 `44.31`, faster than AWQ `54.49`) / **`2,210 tok/s`** prefill (`+110%` vs stock `1,052`).
- **Served Assistant (`SPEC_TOKENS=4`, `int8` KV, `w4rescore` heads):** **`111.7 tok/s`** (`c=1`, **`+20.9%`** vs FP8 `92.4`, **`+3.9%`** vs AWQ `107.5`) / **`235.9 tok/s`** (`c=4`, **`+22.7%`** vs FP8 `192.3`).
- **Memory (`GPU_UTIL=0.80`):** `17.91 GiB` weights (vision + assistant + `w4rescore`), `78.57 GiB` `int8` KV (`4.87M` tokens, `18.57×` @ 262k).
- **Flags:** Add `--attention-backend=TRITON_ATTN --mm-encoder-attn-backend=TRITON_ATTN --kv-cache-dtype=int8_per_token_head`, `STRIX_LM_HEAD_W8=w4rescore`, and `STRIX_DRAFT_HEAD_W4=128`.

</details>

## License & Attribution

Base weights by Google DeepMind under **Apache 2.0** (`https://ai.google.dev/gemma/docs/gemma_4_license`). This quantized derivative inherits the upstream license.
