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

These weights from [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) are quantized for Tenstorrent Tensix NPUs, with the files in `text-bfp4-packed/`. Vision and MTP weights are omitted, and drafting is disabled.

## Folders

| Folder | Formats | Size (GB, packed) | Mean KL to BF16 |
| --- | --- | --- | --- |
| **Xylolabs text-BFP4** `text-bfp4-packed/` | Routed experts bfloat4_b; attention/shared experts/LM head bfloat8_b; the rest bf16; stored as Tensix tiles | 21.242 | 0.058006 |

`text-bfp4-packed/` stores the quantized weights as TT-NN Tensix tile bytes (`tensix_pack.json`, `quant4.json`); it loads with [tensix-runner](https://github.com/XylolabsInc/tensix-runner), or unpacks to bf16 with `tensix_bfp.packed` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq). Its size is the total folder size. The packed folder holds values identical to the unpacked grid up to the sign of zero (-0.0 loads as +0.0).

Requires tensix-runner e4361257 or later.

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

KL covers 8,188 positions from English/Korean raw texts.

## How to run

```bash
hf download Xylolabs/Ornith-1.5-35B-A3B-Tenstorrent-Tensix --include "text-bfp4-packed/*" --local-dir Ornith-1.5-35B-A3B-Tenstorrent-Tensix
```

Run with [tensix-runner](https://github.com/XylolabsInc/tensix-runner) (`e4361257` or later):

```bash
tensix-runner run Ornith-1.5-35B-A3B-Tenstorrent-Tensix/text-bfp4-packed "What is the capital of France?"
```

To unpack a folder into a bf16 checkpoint for Transformers, use `tensix_bfp.packed` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq):

```bash
python -m tensix_bfp.packed unpack Ornith-1.5-35B-A3B-Tenstorrent-Tensix/text-bfp4-packed Ornith-1.5-35B-A3B-Tenstorrent-Tensix/text-bfp4-bf16
```

Use Transformers 5.23.0 and PyTorch.
## License

MIT, as the pinned Ornith model card declares (`LICENSE`). Inherited Qwen3.5 components keep Apache 2.0 and
Copyright 2026 Alibaba Cloud (`UPSTREAM_QWEN_LICENSE`). `NOTICE` lists the inheritance and the text-only
changes. Xylolabs' helpers, including

## Citation

Cite the [original Ornith 1.5 release](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
