---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
tags:
- mlx
- quantized
- qwen38
---

<div align="center">

<img class="block dark:hidden mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="256" height="40">
<img class="hidden dark:block mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg" alt="Xylolabs" width="256" height="40">

<h1>Qwen3.8-27B MLX 4-bit</h1>

</div>

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) converted to [MLX](https://github.com/ml-explore/mlx) for `mlx-lm`, text only: the vision tower and the MTP layer are left out.

## How to run

```sh
pip install mlx-lm==0.32.2

mlx_lm.generate --model Xylolabs/Qwen3.8-27B-MLX-4bit --prompt "Explain how a heat pump works."
mlx_lm.chat     --model Xylolabs/Qwen3.8-27B-MLX-4bit
```

The model thinks by default; add `--chat-template-config '{"enable_thinking": false}'` to `mlx_lm.generate` to answer directly.

## Accuracy

KL and top-1 against BF16.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLX 8-bit | 28.58 GB | 0.000384 | 99.19% | 0.001776 | 99.29% | 0.000244 | 99.08% |
| lmstudio-community 8-bit | 28.58 GB | 0.001040 | 98.00% | 0.001860 | 98.26% | 0.000762 | 98.31% |
| MLX 4-bit | 15.13 GB | 0.024419 | 92.25% | 0.033275 | 93.91% | 0.044713 | 92.14% |
| lmstudio-community 4-bit | 15.13 GB | 0.045966 | 90.01% | 0.064137 | 91.24% | 0.045938 | 88.57% |
| mlx-community 4-bit | 15.13 GB | 0.045731 | 89.97% | 0.060903 | 91.43% | 0.046112 | 88.47% |

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-MLX-4bit/resolve/main/accuracy-kl-dark.png" alt="Mean KL divergence by size">

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-MLX-4bit/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by size">

## Which file for your hardware

| Hardware | Memory | File | Context |
|---|---|---|---:|
| Mac Studio M5 Max, 32-core GPU | 36 GB unified | `Xylolabs/Qwen3.8-27B-MLX-4bit` (4-bit, 15.1 GB) | 147K |
| Mac Studio M5 Max, 40-core GPU | 48 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 80K |
| Mac Studio M5 Max, 40-core GPU | 64 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 256K |
| Mac Studio M5 Ultra | 96 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 256K |
| Mac Studio M5 Max, 40-core GPU | 128 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 256K |
| Mac Studio M5 Ultra | 256 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 256K |
| Mac Studio M5 Ultra, 80-core GPU | 512 GB unified | `Xylolabs/Qwen3.8-27B-MLX-8bit` (8-bit, 28.6 GB) | 256K |

## License and notices

Apache License 2.0, copied in `LICENSE`. We converted the weights to MLX and quantized them; see `NOTICE`.

## Updates

- 2026-12-02: Replaced 4-bit weights with Hessian-ordered 2-pass OBS and full-Hessian scale/bias refit at the same 15.13 GB size (WikiText-2 KL 0.045196 to 0.024419, Chat KL 0.060599 to 0.033275, Held-out KL 0.045803 to 0.044713, held-out top-1 88.90% to 92.14%); accuracy table and charts refreshed.
- 2026-11-29: Charts redrawn in the dark theme with fewer point labels.
- 2026-11-28: Card text trimmed; third-party rows added.
- 2026-11-27: First release.
