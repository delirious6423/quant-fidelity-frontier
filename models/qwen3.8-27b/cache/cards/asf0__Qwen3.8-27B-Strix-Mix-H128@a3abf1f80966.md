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
- lut16
- dense
---

# Qwen3.8-27B-Strix-Mix-H128

**AMD Strix Halo (`gfx1151`, `libstrix`) exclusive** quantization of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Dense LUT16-g32 + W8-g32 + Hadamard-128 baked overlay + KL-QAD; `22.0 GiB` on disk).

> **Requirement:** Requires [`asf0/libstrix`](https://github.com/asf0/libstrix) (`strix-vllm` Docker image) for Hadamard-128 fused norms / `LUT16` or `W5` kernels and `strix_overlay_v1` loading. For upstream stock vLLM on NVIDIA/AMD GPUs, see the [GSQ-RCO Universal W4A16 (vLLM)](https://huggingface.co/collections/asf0/gsq-rco-universal-w4a16-vllm-6b2b65be55a93c00ea0d837c) collection instead.

## Quantization Method

- Hadamard-128 rotated `LUT16-g32` + `W8-g32` mixed-precision dense backbone with baked `strix_overlay.safetensors`.
- 160-step end-to-end KL-QAD; passes `kv_pressure.py` (`17` preemptions, `12/12` clean, `0` corrupted).

## Accuracy & Strix Halo Verification

Evaluated on AMD Strix Halo (`gfx1151`, `strix-vllm`) with held-out WikiText-2 `depth=2048` (`<bos>`) and paired greedy GSM8K (`n=250`, thinking off):

| Metric | Value |
| --- | --- |
| BOS-KLD @ 2k (`STRIX_NPU=1`, vs BF16) | **`0.01015`** (`p95 = 0.0367`, **`96.06%`** top-1, PPL `3.802 → 3.814`, `+0.33%`) |
| Paired GSM8K (`n=250`, vs FP8 `237/250`) | **`239/250 (95.6%)`** (`+4/-2`, McNemar **`p = 0.6875`** — beats FP8) |
| DFlash2 Spec Speed (`s=7`, `n=1 / n=4`) | **`40.7 / 113.4 tok/s`** (`78.3%` NPU busy @ 8k) |

## Usage (`libstrix`)

Use the [`qwen3.8-27b-strix-mix-df2.yaml`](https://github.com/asf0/libstrix/blob/main/docker/recipes/qwen3.8-27b-strix-mix-df2.yaml) recipe in `asf0/libstrix`:

```bash
docker compose -f docker/recipes/qwen3.8-27b-strix-mix-df2.yaml up -d
```
