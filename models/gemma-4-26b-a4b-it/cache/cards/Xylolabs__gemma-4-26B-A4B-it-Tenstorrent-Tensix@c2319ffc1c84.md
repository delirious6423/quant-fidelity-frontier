---
license: apache-2.0
base_model:
- google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- tenstorrent
- tensix
- tt-metal
- ttnn
- tt-forge
- block-floating-point
- bfloat4_b
- bfloat8_b
- quantized
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>gemma-4-26B-A4B-it for Tenstorrent Tensix</h1>

</div>

Tile-packed `bfloat4_b` and `bfloat8_b` exports of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) for Tenstorrent Tensix NPUs (requires [tensix-runner](https://github.com/XylolabsInc/tensix-runner) `e4361257`+).

## Folders

| Folder | Formats | Size (GB) | Mean KL | Top-1 (%) |
| --- | --- | ---: | ---: | ---: |
| `bfp4-packed/` | Attention, MLP, routed experts `bfloat4_b`; routers, head, vision, rest `bf16` (Tensix tiles) | 17.926 | 0.14638 | 87.24 |
| `bfp8-packed/` | Attention, MLP, routed experts `bfloat8_b`; routers, head, vision, rest `bf16` (Tensix tiles) | 30.168 | 0.00804 | 96.97 |

KL and top-1 cover 8,048 English and Korean chat positions (WikiText-2 test, Korean Wikipedia). Full tables: [BENCHMARKS.md](./BENCHMARKS.md).

## Blackhole p300c benchmarks

Measured on Tenstorrent Blackhole p300c (TT-QuietBox 2, 180 W TDP, batch 1, plain decode, traced `--kernels`, `fc5416c` 1c / `f80b900` 2c / `cdf96e7` 4c, `ttnn 0.83.0`; min layer PCC `0.999984` 1c / `0.999530` 2c/4c, 2c/4c `eager==traced 32/32`). Image + text (`--image`) runs on Blackhole with `tensix-runner` `75a66da`+.

| Folder | Chips | pp512 (tok/s) | tg128 d0 (tok/s) | tg128 d4096 (tok/s) | Sustained tg (tok/s) | Power (W) | Energy (J/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bfp4-packed/` | 1 | 2,676 | 88.67 | 79.07 | 98.52 | 65.2 | 0.662 |
| `bfp4-packed/` | 2 (TP2) | 2,611 | 92.74 | 87.29 | 115.86 | 109.8 | 0.948 |
| `bfp4-packed/` | 4 (TP4) | 3,004 | 94.99 | 95.76 | 122.82 | 200.6 | 1.633 |

## How to run

```bash
hf download Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix --include "bfp4-packed/*" --local-dir gemma-4-26B-A4B-it-Tenstorrent-Tensix
tensix-runner run gemma-4-26B-A4B-it-Tenstorrent-Tensix/bfp4-packed "What is the capital of France?"
```

Unpack to `bf16` with `python -m tensix_bfp.packed unpack` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq).

## License

Apache 2.0 (`LICENSE`). Changes are listed in `NOTICE`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
