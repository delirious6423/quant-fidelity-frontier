---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
pipeline_tag: text-generation
tags:
- analog-ic-layout
- eda
- sky130
- fp8
- tsumiki
- code-generation
- arxiv:2612.03056
---

# TSUMIKI-27B-FP8 (`v3.0`, Standalone Block-FP8) — Analogue IC Layout Model

Standalone merged **128×128 Block-FP8 (`float8_e4m3fn`)** release of [`TSUMIKI-27B`](https://huggingface.co/keio-csg/tsumiki-27b-lora) (`r=32` LoRA merged into `Qwen/Qwen3.8-27B` in fp32 and quantized to native Block-FP8). Serves out-of-the-box with a single `vllm serve` command—**no `--enable-lora` required** and **`27.64 GiB`** loaded weight VRAM.

- **Code, Compiler, Verifier & 253-Task SKY130 Benchmark:** https://github.com/Keio-CSG/tsumiki (tag [`v3.0`](https://github.com/Keio-CSG/tsumiki/releases/tag/v3.0), commit `208901a`)
- **BF16 LoRA Adapter:** [`keio-csg/tsumiki-27b-lora`](https://huggingface.co/keio-csg/tsumiki-27b-lora)
- **Compact Single-GPU 9B Variant:** [`keio-csg/tsumiki-9b-lora`](https://huggingface.co/keio-csg/tsumiki-9b-lora)
- **Public Benchmark Dataset:** [`keio-csg/tsumiki-sky130-bench`](https://huggingface.co/datasets/keio-csg/tsumiki-sky130-bench)
- **Quantization:** Fine-grained 128×128 Block-FP8 (`e4m3`, dynamic activations; `27.64 GiB` loaded weights)
- **License:** Apache-2.0

## Single-GPU FP8 Verification & Measured Throughput (1× NVIDIA RTX PRO 6000 Blackwell)

- **BF16-vs-FP8 Parity (32 Post-Layout RC-PEX Circuits, 4×5 budget):** Standalone Block-FP8 reaches **`21/32`** (`17/20` Leaf-Electrical + `4/12` Hard-12), matching BF16 LoRA **`21/32`** (`18/20` Leaf-Electrical + `3/12` Hard-12).
- **Loaded Model Weight VRAM:** **`27.64 GiB`** (fits comfortably on a single 48–96 GB GPU or 2× 24–32 GB GPUs).
- **Measured Generation Speed (`max-model-len 16384`, 1× GPU):**
  - Single-stream (`1` request): **`24.7 tok/s`**
  - Batched (`4` concurrent requests): **`89.6 tok/s` aggregate** (`22.4 tok/s` per stream)

## Quickstart (1-Command Standalone vLLM on 1 GPU)

```bash
vllm serve keio-csg/tsumiki-27b-fp8 \
  --language-model-only \
  --max-model-len 16384
```
