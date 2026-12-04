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

Each plot averages WikiText-2, chat, and held-out scores against the model's BF16 weights.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLX 8-bit | 28.580 GB | 0.000384 | 99.186% | 0.001776 | 99.294% | 0.000244 | 99.078% | 7/7 |
| lmstudio-community MLX 8-bit | 28.579 GB | 0.001040 | 98.000% | 0.001860 | 98.255% | 0.000762 | 98.314% | 7/7 |
| MLX 4-bit | 15.133 GB | 0.024419 | 92.245% | 0.033275 | 93.908% | 0.044713 | 92.137% | 7/7 |
| lmstudio-community MLX 4-bit | 15.133 GB | 0.045966 | 90.010% | 0.064137 | 91.235% | 0.045938 | 88.569% | 7/7 |
| mlx-community MLX 4-bit | 15.133 GB | 0.045731 | 89.971% | 0.060903 | 91.431% | 0.046112 | 88.471% | 7/7 |
| BF16 | 55.563 GB |  |  |  |  |  |  | 7/7 |

<img src="./accuracy-kl-dark.png" alt="Mean KL divergence by file size">

<img src="./accuracy-top1-dark.png" alt="Top-1 agreement with BF16 by file size">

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

- 2026-12-03: Rebuilt the accuracy table, CSV and charts.
- 2026-12-02: Updated 15.13 GB 4-bit scores. KL (Wiki/chat/held-out) 0.045196→0.024419, 0.060599→0.033275, 0.045803→0.044713. Held-out top-1 88.90%→92.14%.
- 2026-11-29: Charts redrawn in the dark theme with fewer point labels.

