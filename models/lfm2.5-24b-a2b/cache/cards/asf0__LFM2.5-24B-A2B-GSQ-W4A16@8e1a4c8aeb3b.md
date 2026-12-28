---
library_name: transformers
license: other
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

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) GSQ-RCO **v4.5** mixed-precision quantization of [`LiquidAI/LFM2.5-24B-A2B`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) (40L hybrid short-conv + attention MoE (64 routed experts), 100% W8A16-g128 dense backbone).

Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops or custom kernels (`14.8 GiB` on disk).

## Quantization Method (GSQ-RCO MoE v4.5)

- **Format:** Standard `compressed-tensors` `pack-quantized` (`W4A16-g32` routed experts + `100% W8A16-g128` dense backbone).
- **Stage 1 (v4.5 512-seq GPTQ+CD):** 512 × 1024 calibration with `--intra-actorder`, `--cd-passes 3`, and `--swiglu-w-balance`.
- **Stage 2 (Variance-Normalized RCO):** Promoted top-6 outlier MoE layers to `W8A16-g128`.
- **Stage 3 (Full-Scale 65-Bin Tail-KL QAD):** Full `[E,N,G]` expert scales + dense scales + RMSNorms fine-tuned for 160 steps (`val_kl = 0.05184 *BEST*`).

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>`, paired greedy GSM8K `n=250`, thinking off):

| Metric | Value |
| --- | --- |
| `libstrix` BOS-KLD @ 2k | **`0.06759`** (`p95 = 0.2424`, `88.76%` top-1, `top20_mass Δ = -0.0024`) |
| Stock vLLM BOS-KLD @ 2k (`STRIX_DISABLE=all`) | **`0.07219`** (`p95 = 0.2468`, `88.25%` top-1, `top20_mass Δ = -0.0032`) |
| Paired GSM8K (`n=250`, `--strip-think` vs BF16 `183/250`) | **`179/250`** stripped (`194/250` raw), McNemar **`p = 0.6835`** (PASS) |

## Usage (Upstream vLLM)

```bash
vllm serve asf0/LFM2.5-24B-A2B-GSQ-W4A16 \
  --max-model-len 131072
```

<details>
<summary>AMD Strix Halo (libstrix / XDNA2 NPU) notes & throughput</summary>

- Recipe: `docker/recipes/lfm2.5-24b-gsq-ds.yaml` (`smoke.py` PASS, `16.08 GiB` weights, `81.2 GiB` KV / `5.31M` tokens).
- DSpark speculative decode: **`70.3 tok/s`** (`n=1`, `3.18 tok/step`) / **`125.2 tok/s`** (`n=4`); plain prefill `5.8–6.2k tok/s`.

</details>
