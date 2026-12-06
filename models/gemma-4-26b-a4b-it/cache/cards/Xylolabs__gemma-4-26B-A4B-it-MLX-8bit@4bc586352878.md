---
license: apache-2.0
base_model:
- google/gemma-4-26B-A4B-it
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

<h1>gemma-4-26B-A4B-it MLX 8-bit</h1>

</div>

MLX text weights from [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) for `mlx-lm`, with the vision tower left out.

## How to run

```sh
pip install mlx-lm==0.32.2

mlx_lm.generate --model Xylolabs/gemma-4-26B-A4B-it-MLX-8bit --prompt "What is the capital of Australia?"
```

## Accuracy

Reference: llama.cpp's BF16 GGUF on chat-template text.

| Quant | Size | KL | top-1 |
|---|---:|---:|---:|
| **Xylolabs MLX 8-bit** | 26.81 GB | 0.005099 | 97.60% |
| [**Xylolabs MLX 4-bit**](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-4bit) | 14.467689 GB | 0.076783 | 90.142% |

All files and rivals: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-8bit/resolve/main/accuracy-kl-dark.png" alt="KL divergence by file size, chat-template text">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-8bit/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size, chat-template text">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-8bit/resolve/main/accuracy-rawtext-kl-dark.png" alt="Mean KL on raw text by file size">

## Which file for your hardware

| Hardware | Memory | File | Context |
|---|---|---|---:|
| Apple silicon | 128 GB unified | `Xylolabs/gemma-4-26B-A4B-it-MLX-8bit` (8-bit, 26.8 GB) | 32K |
| Apple silicon | 256 GB unified | `Xylolabs/gemma-4-26B-A4B-it-MLX-8bit` (8-bit, 26.8 GB) | 32K |
| Apple silicon | 512 GB unified | `Xylolabs/gemma-4-26B-A4B-it-MLX-8bit` (8-bit, 26.8 GB) | 32K |

## License and notices

Apache License 2.0, copied in `LICENSE`. We converted the weights to MLX and quantized them; see `NOTICE`.

## Updates

- 2026-12-05: Moved the full comparison to BENCHMARKS.md.
- 2026-12-02: MLX 4-bit row, CSV and charts updated for the replaced 4-bit weights.
- 2026-11-28: Third-party rows added.

