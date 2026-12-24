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

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) mixed-precision quantization of [`LiquidAI/LFM2.5-24B-A2B`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) (`40L`, `64` routed experts, hybrid short-conv + attention). Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops, fits comfortably inside a **16 GB GPU** (**13.57 GiB** VRAM vs `48.19 GiB` BF16 / `24.53 GiB` FP8), matches FP8 on paired GSM8K (**`50.8%`** vs `51.6%`, `p = 0.856`), and beats FP8 on `c=4` DSpark speculative acceptance (`3.14` vs `2.98 tok/step`).

## Quantization Method

- **Format:** Standard `compressed-tensors` (`pack-quantized`, symmetric `uint4b8` + `uint8b128`, zero custom kernels required).
- **Stage 1 — Block-wise GSQ + Per-Expert Act-Order GPTQ:** Every dense linear across all 40 layers (short-conv `in_proj`/`out_proj`, attention `qkv_proj`/`out_proj`, and dense layers `0–1` MLP) is calibrated with 150 steps of differentiable straight-through Gradient-Steered Quantization (`W4A16-g32`, `lr=0.03`) over 64 × 1024-token multi-domain sequences (WikiText-103, Python code, GSM8K, French & Spanish Wikipedia). All `38 × 64` routed MoE experts (`w1`/`w3`/`w2`) are calibrated with exact per-expert input Hessians via Cholesky **Act-Order GPTQ (`W4A16-g32`)**.
- **Stage 2 — Sensitivity-Guided RCO:** Promotes the top **15%** extra-byte budget (**33 dense linear projections**) to **`W8A16-g128`** atomically along vLLM's fused-module boundaries.
- **Stage 3 — End-to-End Scale & RMSNorm KL-QAD:** With discrete integer grids frozen, all per-group scales and RMSNorm weights are fine-tuned for 160 steps against cached BF16 teacher top-64 logprobs (256 × 1024-token sequences; lowest validation KL snapshot restored).
- **Untouched in BF16:** `embed_tokens`, `lm_head`, short-conv depthwise kernels (`short_conv.conv`), and MoE routers (`feed_forward.gate`).

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>`, paired greedy GSM8K `n=250`, thinking off):

| Checkpoint | Disk | VRAM (stock vLLM) | BOS-KLD @ 2k (↓) | PPL vs BF16 (`5.917`) | DSpark `tok/step` (`c=1` / `c=4`) | Paired GSM8K (`n=250`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM2.5-24B-A2B` (BF16 ref) | 45 GB | 48.19 GiB | 0.000 | `5.917` | — | — |
| `LFM2.5-24B-A2B-FP8` | 24 GB | 24.53 GiB | `0.04992` | `6.076 (+2.67%)` | `3.12 / 2.98` | `129/250 (51.6%)` |
| **`GSQ-W4A16`** | **13 GB** | **13.57 GiB** | `0.13857` | **`5.674 (-4.12%)`** | **`3.07 / 3.14`** | **`127/250 (50.8%)`** |

- **Paired GSM8K (`n=250`, DSpark `SPEC_TOKENS=4`):** **`127/250 (50.8%)`** vs FP8 `129/250 (51.6%)` (`only FP8 = 16`, `only GSQ = 14`, exact two-sided McNemar **`p = 0.856`** — statistically indistinguishable at half the footprint).
- **DSpark alignment (`LiquidAI/LFM2.5-24B-A2B-DSpark`, `SPEC_TOKENS=4`):** **`3.07 tok/step`** (`c=1`: `[76.4%, 57.0%, 41.9%, 32.0%]`) and **`3.14 tok/step`** (`c=4`: `[77.7%, 58.8%, 44.6%, 33.3%]`, ahead of FP8's `2.98 tok/step`).
- **End-to-end serving checks:** Text, long prefill (`4206 tok`), `lfm2` tool calling, and `deepseek_r1` reasoning parser all verified PASS.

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
