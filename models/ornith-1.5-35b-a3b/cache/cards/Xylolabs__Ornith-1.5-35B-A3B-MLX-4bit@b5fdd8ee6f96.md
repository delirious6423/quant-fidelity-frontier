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

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-mlx-4bit/) and [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)

Apple Silicon MLX 4bit quantization of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (`10fbf86f`), paired with [Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit).

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit in mlx-lm. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
mlx_lm.generate --model Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit --prompt "Hello"
```

For MTP speculative decoding in `oMLX >= 0.8.6rc1`, enable `mtp_enabled = true` in model settings:

```sh
hf download Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit --local-dir ./models/Ornith-1.5-35B-A3B-MLX-4bit
omlx serve --model-dir ./models
```

## Accuracy

Mean KL divergence and top-1 token agreement against the BF16 reference on WikiText-2, chat, and held-out prose.

| Quant | Size (GB) | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |

|---|---:|---:|---:|---:|---:|---:|---:|---:|

| **Xylolabs MLX 4-bit** (below 4.5 bpw; for memory-limited setups) | 22.298 | 0.045724 | 90.73% | 0.035178 | 93.41% | 0.043632 | 91.73% | 7/7 (7-prompt) |

| [**Xylolabs MLX 8-bit**](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit) | 37.734 | 0.022047 | 93.62% | 0.013537 | 95.94% | 0.016231 | 94.55% | 7/7 (7-prompt) |

| [**Xylolabs MLX 6-bit**](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-6bit) | 29.074 | 0.026272 | 92.89% | 0.018060 | 95.30% | 0.020137 | 93.98% | 7/7 (7-prompt) |

| [**Xylolabs MLX 3-bit**](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-3bit) (below 4.5 bpw; for memory-limited setups) | 17.601 | 0.108708 | 86.13% | 0.082174 | 89.66% | 0.114123 | 86.49% | 38/40 |

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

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
