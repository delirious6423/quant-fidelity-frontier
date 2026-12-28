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

4-bit MLX weights of [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) for `mlx-lm`. At 22.298 GB they pick the same next token as the BF16 model 92.0% of the time.

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-mlx-4bit/) and [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit in mlx-lm. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
pip install -U mlx-lm
mlx_lm.generate --model Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit --prompt "Hello"
```

For MTP speculative decoding, use `oMLX >= 0.8.6rc1` and set `mtp_enabled = true` in the model settings.

```sh
hf download Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit --local-dir ./models/Ornith-1.5-35B-A3B-MLX-4bit
omlx serve --model-dir ./models
```

- Weights take 22.298 GB. A 36 GB Mac fits a 32K context.

## Accuracy

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-4bit/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size">

KL measures divergence from BF16 on WikiText-2, chat and held-out text (lower is better). Top-1 is how often both models pick the same token.

| Weights | Size (GB) | Mean KL | Mean Top-1 |
|---|---:|---:|---:|
| [Xylolabs MLX 3-bit](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-3bit) | 17.601 | 0.1017 | 87.4% |
| **Xylolabs MLX 4-bit** | 22.298 | 0.0415 | 92.0% |
| ornith-ai MLX 6-bit | 28.169 | 0.0296 | 93.0% |
| [Xylolabs MLX 6-bit](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-6bit) | 29.074 | 0.0215 | 94.1% |
| [Xylolabs MLX 8-bit](https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-MLX-8bit) | 37.734 | 0.0173 | 94.7% |

Our 3-bit and 4-bit weights are below 4.5 bpw.

Other publishers' files, texts and method: [BENCHMARKS.md](./BENCHMARKS.md).
