---
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
quantized_by: asf0
tags:
- libstrix
- strix-halo
- amd-rocm
- gfx1151
- hadamard128
- gsq-rco
- kl-qad
- vllm
- w5a16
- dense
- overlay
---

# Qwen3.8-27B-Strix-Overlays

**AMD Strix Halo (`gfx1151`, `libstrix`) exclusive** quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (0% 4-bit Strix-W5+H128 dense overlay (80% W5A16-g32 + 20% W8A16-g32 + H128 + KL-QAD norms); `17.3 GiB` on disk).

> **Requirement:** Requires [`asf0/libstrix`](https://github.com/asf0/libstrix) (`strix-vllm` Docker image) for Hadamard-128 fused norms / `LUT16` or `W5` kernels and `strix_overlay_v1` loading. For upstream stock vLLM on NVIDIA/AMD GPUs, see the [GSQ-RCO Universal W4A16 (vLLM)](https://huggingface.co/collections/asf0/gsq-rco-universal-w4a16-vllm-6b2b65be55a93c00ea0d837c) collection instead.

## Quantization Method

- Drop-in `strix_overlay_v1` overlay (`qwen38-27b-strix-w5-h128.safetensors`) applied on top of `Qwen/Qwen3.8-27B` via `STRIX_QWEN35_OVERLAY`.
- 0% 4-bit weights: `80% W5A16-g32` + `20% W8A16-g32` + Hadamard-128 rotation + 160-step KL-QAD.
- Cuts BOS-KLD by `-33%` vs `Strix-Mix-H128` (`0.00686` vs `0.01015`), matching FP8 accuracy at ~half the footprint.

## Accuracy & Strix Halo Verification

Evaluated on AMD Strix Halo (`gfx1151`, `strix-vllm`) with held-out WikiText-2 `depth=2048` (`<bos>`) and paired greedy GSM8K (`n=250`, thinking off):

| Metric | Value |
| --- | --- |
| BOS-KLD @ 2k (`STRIX_NPU=1`, vs BF16) | **`0.00686`** (`p95 = 0.0231`, **`97.02%`** top-1, PPL `3.802 → 3.808`, **`+0.15%`**) |
| Paired GSM8K (`n=250`, vs FP8 `237/250`) | **`237/250 (94.8%)`** (`+4/-4`, McNemar **`p = 1.0000`** — exact FP8 tie!) |
| XDNA2 NPU Prefill (`DENSE_MLP`) | `759 tok/s` (2k, `+26.2%`) / **`926 tok/s`** (8k, **`+37.2%`**, `85.2%` NPU busy) |
| DFlash2 Spec Speed (`s=7`, `n=1 / n=4`) | **`37.9 / 104.1 tok/s`** (`4.66 tok/step`; `26.94 GiB` weights+draft, `53.53 GiB` KV) |

## Usage (`libstrix`)

Use the [`qwen3.8-27b-strix-w5-df2.yaml`](https://github.com/asf0/libstrix/blob/main/docker/recipes/qwen3.8-27b-strix-w5-df2.yaml) recipe in `asf0/libstrix`:

```bash
docker compose -f docker/recipes/qwen3.8-27b-strix-w5-df2.yaml up -d
```
