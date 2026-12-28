---
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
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

# Qwen3.8-Flash-Next-GSQ-W4A16

Universal **stock-vLLM-compatible** (`compressed-tensors` `pack-quantized`) GSQ-RCO **v4.5** mixed-precision quantization of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (48L, 512 routed experts + shared expert, 47.7 GiB FP8 PLE n-gram table, QSA + GDN hybrid).

Runs out of the box in upstream **vLLM** (NVIDIA Marlin, AMD ROCm, and unified-memory GPUs) with zero custom ops or custom kernels (`126.5 GiB` on disk).

## Quantization Method (GSQ-RCO MoE v4.5)

- **Format:** Standard `compressed-tensors` `pack-quantized` (`W4A16-g32` routed experts + `100% W8A16-g128` dense backbone across 300 dense units + `float8_e4m3fn` PLE).
- **Stage 1 (v4.5 512-seq GPTQ+CD):** 512 × 1024 calibration with `--intra-actorder`, `--cd-passes 3` vectorized Hessian Coordinate Descent, and `--swiglu-w-balance`.
- **Stage 2 (Variance-Normalized RCO):** Promoted top-3 outlier MoE layers (`L32, L35, L36`, 1,536 experts) to `W8A16-g128`.
- **Stage 3 (65-Bin Tail-KL QAD):** 160-step end-to-end KL-QAD (`best val_kl65 = 0.03422`, `94.01%` top-1, `mass_delta = -0.0018`), folded into standard BF16 `weight_scale` tensors.

## Accuracy & Verification

Evaluated on vLLM V1 (held-out WikiText-2 `depth=2048` with `<bos>`, paired greedy GSM8K `n=250`, thinking off):

| Metric | Value |
| --- | --- |
| Stage-3 Validation (`512` seqs) | `val_kl65 = 0.03422`, `val_top1 = 94.01%`, `mass_delta = -0.0018` |
| Stock vs `libstrix` Parity @ 2k | **`0.01870`** (`97.01%` top-1, `top20_mass Δ = -0.0002`, PPL `-0.51%`) |
| Paired GSM8K (`n=250`) | **`244/250 (97.6%)`** (vs v4 `242/250` `p=0.6250`; vs AWQ `243/250` `p=1.0000`) |

## Usage (Upstream vLLM)

```bash
vllm serve asf0/Qwen3.8-Flash-Next-GSQ-W4A16 \
  --engram-config '{"disk_offload": true}' \
  --kv-cache-dtype fp8 \
  --max-model-len 262144 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

<details>
<summary>AMD Strix Halo (libstrix / XDNA2 NPU) notes & throughput</summary>

- Recipe: `docker/recipes/flashnext-gsq-df2.yaml` (`smoke.py` PASS with `Qwen3.8-Flash-Next-DFlash2`, XDNA2 NPU `banks3` 4-bank auto-on).
- Active GPU memory with disk-offloaded PLE: `~73 GiB` + `8.6 GiB` FP8 KV (`>520k` tokens).

</details>
