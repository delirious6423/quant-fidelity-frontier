---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
tags:
- mlx
- quantized
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Ornith-1.5-35B-A3B-MLX-4bit</h1>

</div>

Apple Silicon MLX 4bit quantization of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (`10fbf86f`), paired with [Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit).

## How to run

```bash
mlx_lm.generate --model Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit --prompt "Hello"
```

## Accuracy

Mean KL divergence and top-1 token agreement against the BF16 reference on WikiText-2 and held-out prose.

| Quant | Size | WikiText-2 KL | WikiText-2 top-1 | Held-out KL | Held-out top-1 |
|---|---:|---:|---:|---:|---:|
| **Xylolabs MLX 4-bit OBS** (4-bit/6-bit/8-bit mixed affine g=64, BF16 norms/scales/biases) | 21.39 GB | 0.045142 | 91.28% | 0.046868 | 91.98% |
| [**Xylolabs MLX 8-bit**](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit) | 36.83 GB | 0.02195993075784396 | 93.79411764705883% | 0.015390308492144076 | 95.04901960784314% |

All files and rivals: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="accuracy-mean-kl-dark.png" alt="Ornith-1.5-35B-A3B-MLX mean KL divergence">

<img src="accuracy-top1-dark.png" alt="Ornith-1.5-35B-A3B-MLX top-1 accuracy">

## Hardware

| Hardware | Unified memory | Fit | Context |
|---|---:|---|---:|
| MacBook Pro | 36 GB | `Ornith-1.5-35B-A3B-MLX-4bit` | 32K |
| MacBook Pro / Mac mini | 48 GB | `Ornith-1.5-35B-A3B-MLX-4bit` | 32K |
| MacBook Pro / Mac Studio | 64 GB | `Ornith-1.5-35B-A3B-MLX-4bit` | 32K |
| Mac Studio | 128 GB | `Ornith-1.5-35B-A3B-MLX-4bit` | 32K |
| Mac Studio Ultra | 256 GB | `Ornith-1.5-35B-A3B-MLX-4bit` | 32K |

## Updates

- 2026-12-05: Moved the full comparison to BENCHMARKS.md.
- 2026-12-04: Initial MLX 4bit release with Hessian OBS 4-bit calibration and BF16 KL evaluation.

