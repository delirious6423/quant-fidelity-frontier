---
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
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
- moe
- multimodal
---

# Qwen3.8-Flash-Next-Strix-Mix-H128

**AMD Strix Halo (`gfx1151`, `libstrix`) exclusive** quantization of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (48L Qwen4Exp QSA + GDN hybrid, 512 routed experts + shared expert, 45L `LUT16-g32 + H128` + 3L `INT8 + H128` MoE, 192 `W8-g32 + H128` dense units in baked `strix_overlay.safetensors` (`2.88 GiB`), 47.7 GiB FP8 PLE n-gram table; `131.9 GiB` on disk).

> **Requirement:** Requires [`asf0/libstrix`](https://github.com/asf0/libstrix) (`strix-vllm` Docker image) for Hadamard-128 fused norms / `LUT16` kernels and `strix_overlay_v1` loading. For upstream stock vLLM on NVIDIA/AMD GPUs, see [`asf0/Qwen3.8-Flash-Next-GSQ-W4A16`](https://huggingface.co/asf0/Qwen3.8-Flash-Next-GSQ-W4A16) or the [GSQ-RCO Universal W4A16 (vLLM)](https://huggingface.co/collections/asf0/gsq-rco-universal-w4a16-vllm-6b2b65be55a93c00ea0d837c) collection instead.

## Quantization Method

- Hadamard-128 (`H128`) rotated Hessian-weighted `LUT16-g32` routed experts (45L × 512E) + 3 outlier MoE layers (`L32, L35, L36`) in `INT8 + H128`.
- Baked `strix_overlay.safetensors` (`2.88 GiB`, `192` `W8-g32+H128` dense units) + 47.7 GiB FP8 PLE (disk-offloaded on Strix Halo).
- 160-step end-to-end 65-bin tail-KL QAD across all experts, dense scales, and RMSNorms.

## Accuracy & Strix Halo Verification

Evaluated on AMD Strix Halo (`gfx1151`, `strix-vllm`) with held-out WikiText-2 `depth=2048` (`<bos>`) and paired greedy GSM8K (`n=250`, thinking off):

| Metric | Value |
| --- | --- |
| WikiText-2 PPL (`depth=2048`, `<bos>`) | **`1.595` GPU / `1.609` NPU** (`-1.88%` vs GSQ-W4A16, **`-4.19%`** vs AWQ-W4A16) |
| NPU vs GPU Parity @ 2k | **`0.01816`** (`p95 = 0.0835`, **`96.67%`** top-1, `0` C16 saturations) |
| Paired GSM8K (`n=250`, vs GSQ `244/250`) | **`240/250 (96.0%)`** (McNemar **`p = 0.1250`**; vs AWQ `243/250` `p = 0.2500`) |
| `smoke.py` & `kv_pressure.py` | **PASS** (`76.02 GiB` active GPU, `13.00 GiB` `int8` KV / `768k` tok, NPU `banks3` 5-bank `had=1`, `0` corrupted under preemption) |
| XDNA2 NPU Prefill (`banks3`, 5-bank) | `1,697 tok/s` (2k) / **`2,205 tok/s`** (8k, **`-16.7%` TTFT / `+20.0%` tok/s** vs GPU) / `2,074` (32k) |
| Served DFlash2 `K=4` Spec Speed (`n=1 / 4 / 8`) | **`52.8 / 89.9 / 107.4 tok/s`** (`3.59 tok/step`, `0` bad divergences; nospec `29.1 / 60.6 / 77.2`) |

## Usage (`libstrix`)

Use the [`flashnext-strix-mix-df2.yaml`](https://github.com/asf0/libstrix/blob/main/docker/recipes/flashnext-strix-mix-df2.yaml) recipe in `asf0/libstrix` (pairs with [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)):

```bash
docker compose -f docker/recipes/flashnext-strix-mix-df2.yaml up -d
```
