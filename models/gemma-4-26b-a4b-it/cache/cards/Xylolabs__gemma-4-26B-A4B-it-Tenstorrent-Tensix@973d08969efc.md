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
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>gemma-4-26B-A4B-it for Tenstorrent Tensix</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/gemma-4-26b-a4b-it-tenstorrent-tensix/) and [XylolabsInc/tensix-runner](https://github.com/XylolabsInc/tensix-runner)

Tile-packed `bfloat4_b` and `bfloat8_b` exports of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) for Tenstorrent Tensix NPUs (requires tensix-runner `v0.4.0` or later and [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) `v0.4.0` or later for `bfp8-packed/`).

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix in tensix-runner. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
hf download Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix --include "bfp8-packed/*" --local-dir gemma-4-26B-A4B-it-Tenstorrent-Tensix
git clone --branch v0.4.0 --depth 1 https://github.com/XylolabsInc/tensix-kernels
TT_VISIBLE_DEVICES=0,1 tensix-runner run gemma-4-26B-A4B-it-Tenstorrent-Tensix/bfp8-packed --chips 2 "What is the capital of France?" --trace --kernels tensix-kernels
```

Each start prepares the expert weights for about 7 minutes before it answers.

Unpack to `bf16` with `python -m tensix_bfp.packed unpack` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq).

[oTensix](https://github.com/XylolabsInc/oTensix) name: `gemma4-it:26b`.

## Folders

|Folder|Formats|Size (GB)|Mean KL|Top-1 (%)|
|---|---|---:|---:|---:|
|**Xylolabs BFP4** `bfp4-packed/`|Attention, MLP, routed experts `bfloat4_b`; routers, head, vision, rest `bf16` (Tensix tiles)|17.926|0.14638|87.24|
|**Xylolabs BFP8** `bfp8-packed/`|Attention, MLP, routed experts `bfloat8_b`; routers, head, vision, rest `bf16` (Tensix tiles)|30.168|0.00804|96.97|

KL and top-1 cover 8,048 English and Korean chat positions (WikiText-2 test, Korean Wikipedia). Full tables: [BENCHMARKS.md](./BENCHMARKS.md).

A Blackhole chip has 32 GB. With the cache for one 32K context (7.4 GB), `bfp8-packed/` takes 37.5 GB and needs at least two chips. `bfp4-packed/` takes 25.3 GB and fits one chip.

## Blackhole p300c benchmarks

Blackhole p300c (180 W TDP, batch 1, plain decode, traced `--kernels`, `ttnn 0.83.0`; `bfp4-packed/` source of 2026-12-15 to 2026-12-17, `bfp8-packed/` source of 2026-12-17 + `tensix-kernels`; `eager==traced 32/32` on 2c/4c, min layer PCC `0.999774` to `0.999984`). Images work with `--image`.

|Folder|Chips|pp512 (tok/s)|tg128 d0 (tok/s)|tg128 d4096 (tok/s)|Sustained tg (tok/s)|Power (W)|Energy (J/tok)|
|---|---:|---:|---:|---:|---:|---:|---:|
|`bfp4-packed/`|1|2,676|88.67|79.07|98.52|65.2|0.662|
|`bfp4-packed/`|2 (TP2)|2,611|92.74|87.29|115.86|109.8|0.948|
|`bfp4-packed/`|4 (TP4)|3,004|94.99|95.76|122.82|200.6|1.633|
|`bfp8-packed/`|2 (TP2)|2,874|93.38|88.02|102.04|118.6|1.162|
|`bfp8-packed/`|4 (TP4)|3,219|96.00|92.03|108.94|205.5|1.887|

## License

Apache 2.0 (`LICENSE`). Changes are listed in `NOTICE`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.

