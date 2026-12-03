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

<img class="block dark:hidden mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="256" height="40">
<img class="hidden dark:block mx-auto" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg" alt="Xylolabs" width="256" height="40">

<h1>gemma-4-26B-A4B-it MLX 4-bit</h1>

</div>

[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) is the source model. The [MLX](https://github.com/ml-explore/mlx) weights run with `mlx-lm`, text only without the vision tower.

## How to run

```sh
pip install mlx-lm==0.32.2

mlx_lm.generate --model Xylolabs/gemma-4-26B-A4B-it-MLX-4bit --prompt "What is the capital of Australia?"
```

## Accuracy

The reference for KL and top-1 is llama.cpp's BF16 GGUF on chat-template text (4 English and 4 Korean conversations, 8 x 511 scored tokens), with raw-text KL for WikiText-2, chat and held-out text (40/20/20 chunks of 512) reported in the last chart and the CSV.

| Quant | Size | KL | top-1 |
|---|---:|---:|---:|
| MLX 4-bit | 14.47 GB | 0.076783 | 90.14% |
| MLX 8-bit | 26.81 GB | 0.005099 | 97.60% |
| lmstudio-community 8-bit | 26.81 GB | 0.009752 | 96.55% |
| mlx-community 8-bit | 26.81 GB | 0.009919 | 96.48% |
| lmstudio-community 4-bit | 14.47 GB | 0.155729 | 86.64% |
| mlx-community 4-bit | 14.20 GB | 0.217976 | 84.12% |
| BF16 | 50.51 GB | | |

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-4bit/resolve/main/accuracy-kl-dark.png" alt="KL divergence by file size, chat-template text">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-4bit/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size, chat-template text">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-MLX-4bit/resolve/main/accuracy-rawtext-kl-dark.png" alt="Mean KL on raw text by file size">

## License and notices

Apache License 2.0, copied in `LICENSE`. We converted the weights to MLX and quantized them; see `NOTICE`.

## Updates

- 2026-12-02: Re-quantized MLX 4-bit weights (KL 0.153050 to 0.076783, top-1 86.67% to 90.14%); charts and CSV updated.
- 2026-11-29: Charts redrawn in the dark theme with fewer point labels.
- 2026-11-28: Card text trimmed; third-party rows added.
- 2026-11-27: First release.
