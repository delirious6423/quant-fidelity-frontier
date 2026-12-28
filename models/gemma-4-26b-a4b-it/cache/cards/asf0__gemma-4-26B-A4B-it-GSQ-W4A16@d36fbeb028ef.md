---
library_name: transformers
license: gemma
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

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) GSQ-RCO **v4.5** mixed-precision quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (30L, 128 routed experts + dense MLP, 100% W8A16-g128/BF16 dense backbone).

Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops or custom kernels (`17.9 GiB` on disk).

## Quantization Method (GSQ-RCO MoE v4.5)

- **Format:** Standard `compressed-tensors` `pack-quantized` (`W4A16-g64` routed experts + `W8A16-g128` 128-aligned dense projections + BF16 non-128-aligned `mlp.down_proj` `2112`).
- **Stage 1 (v4.5 512-seq GPTQ+CD):** 512 × 1024 calibration with `--intra-actorder`, `--cd-passes 3`, and `--swiglu-w-balance`.
- **Stage 2 (Variance-Normalized RCO):** Promoted top-5 outlier MoE layers to `W8A16-g128`.
- **Stage 3 (65-Bin Tail-KL QAD):** 160-step end-to-end scale + RMSNorm KL-QAD (`val_kl = 0.47045 *BEST*`), folded into standard BF16 `weight_scale` tensors.

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>`, paired greedy GSM8K `n=250`, thinking off):

| Metric | Value |
| --- | --- |
| `libstrix` BOS-KLD @ 2k | **`0.42252`** (`78.50%` top-1) |
| Stock vLLM BOS-KLD @ 2k (`STRIX_DISABLE=all`) | **`0.44616`** (`78.50%` top-1) |
| Paired GSM8K (`n=250`, vs BF16 `240/250`) | **`240/250 (96.0%)`** (`+2/-2`, McNemar **`p = 1.0000`** — exact BF16 tie!) |

## Usage (Upstream vLLM)

```bash
vllm serve asf0/gemma-4-26B-A4B-it-GSQ-W4A16 \
  --max-model-len 131072 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
```

<details>
<summary>AMD Strix Halo (libstrix / XDNA2 NPU) notes & throughput</summary>

- Recipe: `docker/recipes/gemma-4-26b-gsq.yaml` (`20.38 GiB` weights, `76.14 GiB` KV / `2.40M` tokens).
- Plain 2k speed: `2,120 tok/s` prefill, `43.1 tok/s` decode (`libstrix`) vs `957 tok/s` prefill, `26.6 tok/s` decode (`stock`).

</details>
