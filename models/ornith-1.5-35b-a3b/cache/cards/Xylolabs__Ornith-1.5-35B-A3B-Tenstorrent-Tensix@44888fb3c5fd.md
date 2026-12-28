---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
- ko
tags:
- tenstorrent
- tensix
- tt-metal
- ttnn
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

<h1>Ornith 1.5 35B A3B text decoder for Tenstorrent Tensix</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-tenstorrent-tensix/) and [XylolabsInc/tensix-runner](https://github.com/XylolabsInc/tensix-runner)

These weights from [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) are quantized for Tenstorrent Tensix NPUs in `text-bfp4-packed/`. Text decoder only.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-Tenstorrent-Tensix in tensix-runner. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
hf download Xylolabs/Ornith-1.5-35B-A3B-Tenstorrent-Tensix --include "text-bfp4-packed/*" --local-dir Ornith-1.5-35B-A3B-Tenstorrent-Tensix
git clone --branch v0.4.0 --depth 1 https://github.com/XylolabsInc/tensix-kernels
tensix-runner run Ornith-1.5-35B-A3B-Tenstorrent-Tensix/text-bfp4-packed "What is the capital of France?" --chips 4 --trace --kernels tensix-kernels
```

The first run compiles the kernels and takes longer.

Load directly with [tensix-runner](https://github.com/XylolabsInc/tensix-runner) (`v0.4.0` or later), or unpack packed tiles to BF16 with `python -m tensix_bfp.packed unpack` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq).

## Folders

| Folder | Formats | Size (GB, packed) | Mean KL to BF16 |
| --- | --- | ---: | ---: |
| **Xylolabs text-BFP4** `text-bfp4-packed/` | Routed experts `bfloat4_b`; attention, shared experts, LM head `bfloat8_b`; remaining tensors BF16; stored as Tensix tiles | 21.242 | 0.058006 |

KL covers 8,188 positions from English and Korean raw text. All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md).

## Tenstorrent Blackhole (TT-QuietBox 2)

Measured on Tenstorrent Blackhole `p300c` chips (`180 W` TDP, stock clocks, batch 1, traced decode, MTP off, `ttnn 0.83.0`, `--kernels`; 1c/TP2 on `tensix-runner` source of 2026-12-21, TP4 on source of 2026-12-19 with `FABRIC_1D_RING`). Traced decode matches eager decode on 32/32 greedy tokens.

| Folder | Chips | pp512 (tok/s) | tg128 d=0 (tok/s) | tg128 d=4096 (tok/s) | Sustained decode (tok/s) | Power (W) | Energy (J/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `text-bfp4-packed/` | 1 | 1,441.02 | 76.14 | 75.35 | - | - | - |
| `text-bfp4-packed/` | 2 | 2,219.78 | 105.12 | 104.16 | - | - | - |
| `text-bfp4-packed/` | 4 | 2,837.61 | 95.27 | 93.54 | 107.85 | 185.7 | 1.722 |

## License

MIT, as declared by the upstream model (`LICENSE`). Inherited Qwen3.5 components keep Apache 2.0 and Copyright 2026 Alibaba Cloud (`UPSTREAM_QWEN_LICENSE`); `NOTICE` lists the inheritance and text-only changes. Cite [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
